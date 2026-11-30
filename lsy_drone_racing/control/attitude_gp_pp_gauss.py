"""Gate progress controller with the Gaussian shape on the full MPCC++ cost.

See `gate_progress/controller.py`.
"""

from __future__ import annotations

from lsy_drone_racing.control.gate_progress.controller import GateProgressController


class AttitudeGPPPGauss(GateProgressController):
    """MPPI on the MPCC++ cost plus the gate progress with the Gaussian shape."""

    SHAPE = "gauss"
    TRACKING_SCALE = 1.0
