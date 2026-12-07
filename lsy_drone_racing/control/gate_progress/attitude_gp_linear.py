"""Gate progress controller with the linear shape and small lag and contour weights.

See `gate_progress/controller.py`. The parameters are in
`config/controllers/attitude_gp_linear.toml`.
"""

from __future__ import annotations

from lsy_drone_racing.control.gate_progress.controller import GateProgressController
from lsy_drone_racing.control.mpcc.config import CONFIG_DIR

PARAMS_FILE = CONFIG_DIR / "attitude_gp_linear.toml"


class AttitudeGPLinear(GateProgressController):
    """MPPI mainly on the gate progress with the linear shape, within the MPCC++ tunnel."""

    PARAMS_FILE = PARAMS_FILE
