"""Gate progress controller with the Cauchy shape and small lag and contour weights.

See `gate_progress/controller.py`.
"""

from __future__ import annotations

from lsy_drone_racing.control.gate_progress.controller import GateProgressController
from lsy_drone_racing.control.gate_progress.objective import BARE_TRACKING_SCALE


class AttitudeGPCauchy(GateProgressController):
    """MPPI mainly on the gate progress with the Cauchy shape, within the MPCC++ tunnel."""

    SHAPE = "cauchy"
    TRACKING_SCALE = BARE_TRACKING_SCALE
