"""`AttitudeACMPC` for races with several drones (`scripts/multi_sim.py`).

The policy only sees its own drone's observation; it neither knows nor avoids the other drones.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from lsy_drone_racing.control.attitude_ac_mpc import AttitudeACMPC

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray


class AttitudeACMPCMulti(AttitudeACMPC):
    """AC-MPC policy flying the drone `info["rank"]`."""

    def __init__(self, obs: dict[str, NDArray[np.floating]], info: dict, config: dict):
        """Load the policy for one drone.

        Args:
            obs: The initial observations of all drones, with a leading drone axis.
            info: The initial environment information, including the drone's `rank`.
            config: The race configuration.
        """
        self.rank = info["rank"]
        super().__init__({k: v[self.rank] for k, v in obs.items()}, info, config)

    def compute_control(
        self, obs: dict[str, NDArray[np.floating]], info: dict | None = None
    ) -> NDArray[np.floating]:
        """Compute the attitude command of this drone.

        Args:
            obs: The current observations of all drones.
            info: Optional additional information.

        Returns:
            The action [roll, pitch, yaw, thrust].
        """
        return super().compute_control({k: v[self.rank] for k, v in obs.items()}, info)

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
        own_obs = {k: v[self.rank] for k, v in obs.items()}
        return super().step_callback(action, own_obs, reward, terminated, truncated, info)
