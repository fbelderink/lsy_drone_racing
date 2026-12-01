"""Gate progress controller with the rational shape on the full MPCC++ cost.

See `gate_progress/controller.py` and `gate_progress/shape.py`.
"""

from __future__ import annotations

from lsy_drone_racing.control.gate_progress.controller import GateProgressController
from lsy_drone_racing.control.gate_progress.objective import PP_OVERRIDES


class AttitudeGPPPRational(GateProgressController):
    """MPPI on the MPCC++ cost plus the gate progress with h = (1 - r^2) / (1 + r^2)."""

    SHAPE = "rational"
    TRACKING_SCALE = 1.0
    TUNED_OVERRIDES = PP_OVERRIDES
