"""Gate progress controller with the rational shape clipped at 0 and small lag and contour weights.

See `gate_progress/controller.py` and `gate_progress/shape.py`.
"""

from __future__ import annotations

from lsy_drone_racing.control.gate_progress.controller import GateProgressController
from lsy_drone_racing.control.gate_progress.objective import BARE_TRACKING_SCALE


class AttitudeGPRationalClipped(GateProgressController):
    """MPPI mainly on the gate progress with h = max(0, (1 - r^2) / (1 + r^2)), in the tunnel."""

    SHAPE = "rational_clipped"
    TRACKING_SCALE = BARE_TRACKING_SCALE
