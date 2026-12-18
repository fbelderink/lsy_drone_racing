"""MPPI with L1 adaptive augmentation that tells MPPI about the thrust it cannot compensate.

Like `AttitudeL1MPPI`, the L1 controller adds its compensation to MPPI's command. When the drone
lacks thrust, that compensation can hit its cap or the drone's thrust limit, and MPPI keeps
planning manoeuvres that need more thrust than the drone has. Here, the part of the thrust
compensation that the limits hold back enters MPPI's rollouts as a constant acceleration
(`thrust_shortfall_acc`), so MPPI plans for the weaker drone, as with `AttitudeMPPI`'s own
disturbance estimate. Everything else is that of `AttitudeL1MPPI`; the L1 parameters are in
`attitude_l1_mppi_hybrid.toml`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from lsy_drone_racing.control.attitude_l1_mppi import AttitudeL1MPPI
from lsy_drone_racing.control.mppi.config import CONFIG_DIR
from lsy_drone_racing.control.mppi.l1 import thrust_shortfall_acc

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from lsy_drone_racing.control.utils.types import ObservationDict


class AttitudeL1MPPIHybrid(AttitudeL1MPPI):
    """L1-augmented MPPI whose rollouts include the thrust the L1 controller cannot add."""

    # The filter tracks the full compensation, so the held-back part is known
    _filter_desired = True
    _l1_config_file = CONFIG_DIR / "attitude_l1_mppi_hybrid.toml"

    def compute_control(
        self, obs: ObservationDict, info: dict | None = None
    ) -> NDArray[np.floating]:
        """Compute the command and the thrust shortfall that the next MPPI step plans with.

        Args:
            obs: The current observation of the environment.
            info: Optional additional information as a dictionary.

        Returns:
            The command [roll, pitch, yaw, thrust] as a numpy array.
        """
        action = super().compute_control(obs, info)
        if self._l1 is None:  # on the ground
            self._dist = np.zeros(3, dtype=np.float32)
        else:
            self._dist = self._next_dist()
        return action

    def _next_dist(self) -> NDArray[np.floating]:
        """Acceleration (3,) in m/s^2 that the next MPPI step plans with, see the module."""
        return thrust_shortfall_acc(self._l1, self._params, self._dist_cfg.max)
