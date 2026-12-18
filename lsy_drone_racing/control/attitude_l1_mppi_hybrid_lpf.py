"""L1-augmented MPPI that plans with a low-pass filtered thrust shortfall.

As `AttitudeL1MPPIHybrid`, but the shortfall acceleration passes through a first-order low-pass
filter (cutoff `L1Config.omega_shortfall`) before it enters MPPI's rollouts. Unfiltered, it jumps
between zero and the full gap whenever MPPI's own thrust command crosses the thrust limit, and
MPPI's predictions jump with it from one step to the next. The L1 parameters are in
`attitude_l1_mppi_hybrid_lpf.toml`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from lsy_drone_racing.control.attitude_l1_mppi_hybrid import AttitudeL1MPPIHybrid
from lsy_drone_racing.control.mppi.config import CONFIG_DIR
from lsy_drone_racing.control.mppi.l1 import low_pass

if TYPE_CHECKING:
    from numpy.typing import NDArray


class AttitudeL1MPPIHybridLPF(AttitudeL1MPPIHybrid):
    """L1-augmented MPPI whose rollouts include the low-pass filtered thrust shortfall."""

    _l1_config_file = CONFIG_DIR / "attitude_l1_mppi_hybrid_lpf.toml"

    def _next_dist(self) -> NDArray[np.floating]:
        """The shortfall acceleration (3,) in m/s^2, filtered from the last step's value."""
        target = super()._next_dist()
        # `low_pass` filters towards the negated input, see its docstring
        dist = low_pass(self._dist, -target, self._l1_cfg.omega_shortfall, self._dt)
        return dist.astype(np.float32)
