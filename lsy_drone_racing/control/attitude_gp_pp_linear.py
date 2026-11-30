"""Gate progress controller with the linear shape on the full MPCC++ cost.

See `gate_progress/controller.py`.
"""

from __future__ import annotations

from lsy_drone_racing.control.gate_progress.controller import GateProgressController


class AttitudeGPPPLinear(GateProgressController):
    """MPPI on the MPCC++ cost plus the gate progress with the linear shape."""

    SHAPE = "linear"
    TRACKING_SCALE = 1.0
