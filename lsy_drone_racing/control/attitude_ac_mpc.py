"""Policy trained with AC-MPC (cost map + differentiable MPC) or AC-MLP (`scripts/train_ac_mpc.py`).

The checkpoint directory is read from the environment variable `AC_MPC_CHECKPOINT`, else from
`checkpoint` in `config/controllers/attitude_ac_mpc.toml` (relative to the repository root).
The action is the policy mean without exploration noise, clipped to the action limits.
The controller estimates the delayed thrust from the thrust commands it sent, starting at 0 on the
ground, for policies whose MPC predicts with the so_rpy_rotor_drag model (meta `dynamics`).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
import toml

from lsy_drone_racing.control import Controller
from lsy_drone_racing.control.ac_mpc import checkpoint
from lsy_drone_racing.control.ac_mpc.model import (
    ROTOR_DRAG,
    load_model_params,
    update_thrust_estimate,
)

if TYPE_CHECKING:
    from numpy.typing import NDArray

REPO = Path(__file__).parents[2]
PARAMS_FILE = REPO / "config" / "controllers" / "attitude_ac_mpc.toml"
# Observation entries the policy uses; the others (e.g. visited flags) are not passed to JAX
OBS_KEYS = (
    "pos",
    "quat",
    "vel",
    "ang_vel",
    "n_gates_passed",
    "gate_sequence",
    "gate_sequence_direction",
    "gates_pos",
    "gates_quat",
    "obstacles_pos",
)


def checkpoint_dir() -> Path:
    """The checkpoint directory: `AC_MPC_CHECKPOINT`, else the one in `PARAMS_FILE`."""
    if path := os.environ.get("AC_MPC_CHECKPOINT"):
        return Path(path).expanduser()
    return REPO / toml.load(PARAMS_FILE)["checkpoint"]


class AttitudeACMPC(Controller):
    """Attitude commands from a trained AC-MPC or AC-MLP policy."""

    def __init__(self, obs: dict[str, NDArray[np.floating]], info: dict, config: dict):
        """Load the policy and compile it.

        Args:
            obs: The initial observation of the environment's state.
            info: The initial environment information from the reset.
            config: The race configuration.
        """
        super().__init__(obs, info, config)
        act, meta = checkpoint.load_policy(checkpoint_dir())
        if abs(meta["dt"] - 1.0 / config.env.freq) > 1e-9:
            raise ValueError(f"Policy trained at dt={meta['dt']}, env runs at {config.env.freq} Hz")
        self._n_gates = len(obs["gate_sequence"])
        self._dt = 1.0 / config.env.freq
        self._thrust_model = load_model_params(meta["drone"], ROTOR_DRAG)
        self._thrust_estimate = 0.0  # The drone starts on the ground with the motors off
        self._act = jax.jit(act)
        self._act(self._jax_obs(obs), self._thrust_estimate)  # Compile before the episode starts

    @staticmethod
    def _jax_obs(obs: dict[str, NDArray[np.floating]]) -> dict[str, jax.Array]:
        """The observation entries used by the policy as JAX arrays."""
        return {k: jnp.asarray(obs[k]) for k in OBS_KEYS}

    def compute_control(
        self, obs: dict[str, NDArray[np.floating]], info: dict | None = None
    ) -> NDArray[np.floating]:
        """Compute the attitude command.

        Args:
            obs: The current observation of the environment.
            info: Optional additional information.

        Returns:
            The action [roll, pitch, yaw, thrust].
        """
        action = np.asarray(self._act(self._jax_obs(obs), self._thrust_estimate), dtype=np.float32)
        self._thrust_estimate = float(
            update_thrust_estimate(self._thrust_estimate, action[3], self._thrust_model, self._dt)
        )
        return action

    def step_callback(
        self,
        action: NDArray[np.floating],
        obs: dict[str, NDArray[np.floating]],
        reward: float,
        terminated: bool,
        truncated: bool,
        info: dict,
    ) -> bool:
        """Finish once all gates are passed.

        Returns:
            True if the controller is finished, False otherwise.
        """
        return bool(obs["n_gates_passed"] >= self._n_gates)
