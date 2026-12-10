"""`AttitudeMPPIMPCCPPSplineTuned` for races with several drones (`scripts/multi_sim.py`).

The controller only sees its own drone's observation; it neither knows nor avoids the other drones.
"""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING

from ml_collections import ConfigDict

from lsy_drone_racing.control.attitude_mppi_mpcc_pp_spline_tuned import (
    AttitudeMPPIMPCCPPSplineTuned,
)

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray


def single_drone_config(config: ConfigDict, rank: int) -> ConfigDict:
    """A multi-drone config in the form of a single-drone config for one drone.

    Args:
        config: The multi-drone race configuration with one `env.kwargs` entry per drone.
        rank: Index of the drone.

    Returns:
        A copy with the drone's `env.sensor_range` and an empty `controller` table.
    """
    config = copy.deepcopy(config)
    config.env.sensor_range = config.env.kwargs[rank]["sensor_range"]
    del config["controller"]  # A list with one entry per drone in multi-drone configs
    config.controller = ConfigDict()
    return config


class AttitudeMPPIMPCCPPSplineTunedMulti(AttitudeMPPIMPCCPPSplineTuned):
    """The tuned spline MPCC++ flying the drone `info["rank"]`."""

    def __init__(self, obs: dict[str, NDArray[np.floating]], info: dict, config: dict):
        """Initialize the controller for one drone.

        Args:
            obs: The initial observations of all drones, with a leading drone axis.
            info: The initial environment information, including the drone's `rank`.
            config: The multi-drone race configuration.
        """
        self.rank = info["rank"]
        own_obs = {k: v[self.rank] for k, v in obs.items()}
        super().__init__(own_obs, info, single_drone_config(config, self.rank))

    def compute_control(
        self, obs: dict[str, NDArray[np.floating]], info: dict | None = None
    ) -> NDArray[np.floating]:
        """Compute the attitude command of this drone.

        Args:
            obs: The current observations of all drones.
            info: Optional additional information.

        Returns:
            The command [roll, pitch, yaw, thrust].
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
        """Finish once this drone is done.

        Returns:
            True if the controller is finished, False otherwise.
        """
        own_obs = {k: v[self.rank] for k, v in obs.items()}
        return super().step_callback(action, own_obs, reward, terminated, truncated, info)
