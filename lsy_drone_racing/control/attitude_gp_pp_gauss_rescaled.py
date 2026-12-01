"""Gate progress controller with the rescaled Gaussian shape on the full MPCC++ cost.

See `gate_progress/controller.py` and `gate_progress/shape.py`.
"""

from __future__ import annotations

from lsy_drone_racing.control.gate_progress.controller import GateProgressController
from lsy_drone_racing.control.gate_progress.objective import PP_OVERRIDES


class AttitudeGPPPGaussRescaled(GateProgressController):
    """MPPI on the MPCC++ cost plus the gate progress with the rescaled Gaussian shape."""

    SHAPE = "gauss_rescaled"
    TRACKING_SCALE = 1.0
    TUNED_OVERRIDES = PP_OVERRIDES
