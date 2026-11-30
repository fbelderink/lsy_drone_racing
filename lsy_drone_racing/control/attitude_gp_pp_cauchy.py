"""Gate progress controller with the Cauchy shape on the full MPCC++ cost.

See `gate_progress/controller.py`.
"""

from __future__ import annotations

from lsy_drone_racing.control.gate_progress.controller import GateProgressController


class AttitudeGPPPCauchy(GateProgressController):
    """MPPI on the MPCC++ cost plus the gate progress with the Cauchy shape."""

    SHAPE = "cauchy"
    TRACKING_SCALE = 1.0
