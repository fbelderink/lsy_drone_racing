"""Policy trained with AC-MPC (cost map + differentiable MPC) or AC-MLP (`scripts/train_ac_mpc.py`).

The checkpoint directory is read from the environment variable `AC_MPC_CHECKPOINT`, else from
`checkpoint` in `config/controllers/attitude_ac_mpc.toml` (relative to the repository root).
The action is the policy mean without exploration noise, clipped to the action limits.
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
from lsy_drone_racing.control.ac_mpc.model import denormalize_action, load_model_params
from lsy_drone_racing.control.ac_mpc.networks import build_actor
from lsy_drone_racing.control.ac_mpc.observation import mpc_state, policy_observation
from lsy_drone_racing.control.ac_mpc.ppo import RunningStats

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
        tree, meta = checkpoint.load(checkpoint_dir())
        if abs(meta["dt"] - 1.0 / config.env.freq) > 1e-9:
            raise ValueError(f"Policy trained at dt={meta['dt']}, env runs at {config.env.freq} Hz")
        model = load_model_params(meta["drone"])
        _, actor_mean = build_actor(meta["mode"], meta["horizon"], model, meta["dt"])
        actor_params = tree["params"]["actor"]
        stats = RunningStats(jnp.asarray(tree["obs_mean"]), jnp.asarray(tree["obs_var"]), 1.0)
        self._n_gates = len(obs["gate_sequence"])

        @jax.jit
        def act(drone_obs: dict) -> jax.Array:
            features = stats.normalize(policy_observation(drone_obs))
            mean = actor_mean(actor_params, features, mpc_state(drone_obs))
            return denormalize_action(mean, model)

        self._act = act
        self._act(self._jax_obs(obs))  # Compile before the episode starts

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
        return np.asarray(self._act(self._jax_obs(obs)), dtype=np.float32)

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
