"""Recurrent AC-MPC policy for two-drone races (`scripts/train_ac_mpc_lstm.py`).

The policy sees its own drone like `attitude_ac_mpc.py` and, through its opponent network (an MLP
layer, or an RNN, GRU or LSTM cell), the other drone (`1 - rank`). Once the other drone has crashed
or finished (`opponent_obs.opponent_out`), the network's output is zero and the policy races as if
alone. The checkpoint directory is read from the
environment variable `AC_MPC_LSTM_CHECKPOINT`, else from `checkpoint` in
`config/controllers/attitude_ac_mpc_lstm.toml` (relative to the repository root).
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
from lsy_drone_racing.control.ac_mpc.opponent_obs import OUT_HEIGHT, opponent_out
from lsy_drone_racing.control.attitude_ac_mpc import OBS_KEYS

if TYPE_CHECKING:
    from numpy.typing import NDArray

REPO = Path(__file__).parents[2]
PARAMS_FILE = REPO / "config" / "controllers" / "attitude_ac_mpc_lstm.toml"


def checkpoint_dir() -> Path:
    """The checkpoint directory: `AC_MPC_LSTM_CHECKPOINT`, else the one in `PARAMS_FILE`."""
    if path := os.environ.get("AC_MPC_LSTM_CHECKPOINT"):
        return Path(path).expanduser()
    return REPO / toml.load(PARAMS_FILE)["checkpoint"]


class AttitudeACMPCLSTMMulti(Controller):
    """Attitude commands of drone `info["rank"]` from the recurrent AC-MPC policy."""

    def __init__(self, obs: dict[str, NDArray[np.floating]], info: dict, config: dict):
        """Load the policy and compile it.

        Args:
            obs: The initial observations of both drones, with a leading drone axis.
            info: The initial environment information, including the drone's `rank`.
            config: The race configuration.

        Raises:
            ValueError: If the race does not have two drones or runs at another frequency.
        """
        super().__init__(obs, info, config)
        if len(obs["pos"]) != 2:
            raise ValueError(f"The policy races against one other drone, not {len(obs['pos']) - 1}")
        self.rank = info["rank"]
        self.other = 1 - self.rank
        act, carry, meta = checkpoint.load_recurrent_policy(checkpoint_dir())
        if abs(meta["dt"] - 1.0 / config.env.freq) > 1e-9:
            raise ValueError(f"Policy trained at dt={meta['dt']}, env runs at {config.env.freq} Hz")
        self._n_gates = len(obs["gate_sequence"][self.rank])
        self._act = jax.jit(act)
        self._carry = carry  # Zero: the network steps on the first observation before the action
        self._opponent_airborne = False
        self._opponent_out = False
        own, other = self._jax_obs(obs)
        self._act(own, other, True, carry)  # Compile before the episode starts

    def _jax_obs(
        self, obs: dict[str, NDArray[np.floating]]
    ) -> tuple[dict[str, jax.Array], dict[str, jax.Array]]:
        """The observation entries used by the policy, of the own and the other drone."""
        own = {k: jnp.asarray(obs[k][self.rank]) for k in OBS_KEYS}
        other = {k: jnp.asarray(obs[k][self.other]) for k in OBS_KEYS}
        return own, other

    def _update_opponent_out(self, obs: dict[str, NDArray[np.floating]]) -> None:
        """Track whether the other drone has taken off and whether it is out (stays out)."""
        height = float(obs["pos"][self.other][2])
        self._opponent_out |= bool(
            opponent_out(
                self._opponent_airborne,
                height,
                int(obs["n_gates_passed"][self.other]),
                self._n_gates,
            )
        )
        self._opponent_airborne |= height > OUT_HEIGHT

    def compute_control(
        self, obs: dict[str, NDArray[np.floating]], info: dict | None = None
    ) -> NDArray[np.floating]:
        """Compute the attitude command of this drone and advance its opponent network one step.

        Args:
            obs: The current observations of both drones.
            info: Optional additional information.

        Returns:
            The action [roll, pitch, yaw, thrust].
        """
        self._update_opponent_out(obs)
        own, other = self._jax_obs(obs)
        action, self._carry = self._act(own, other, not self._opponent_out, self._carry)
        return np.asarray(action, dtype=np.float32)

    def step_callback(
        self,
        action: NDArray[np.floating],
        obs: dict[str, NDArray[np.floating]],
        reward: float,
        terminated: bool,
        truncated: bool,
        info: dict,
    ) -> bool:
        """Finish once this drone has passed all gates.

        Returns:
            True if the controller is finished, False otherwise.
        """
        return bool(obs["n_gates_passed"][self.rank] >= self._n_gates)
