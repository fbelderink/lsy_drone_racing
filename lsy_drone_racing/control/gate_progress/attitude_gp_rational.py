"""Gate progress controller with the rational shape and small lag and contour weights.

See `gate_progress/controller.py`. The parameters are in
`config/controllers/attitude_gp_rational.toml`.
"""

from __future__ import annotations

from lsy_drone_racing.control.gate_progress.controller import GateProgressController
from lsy_drone_racing.control.mpcc.config import CONFIG_DIR

PARAMS_FILE = CONFIG_DIR / "attitude_gp_rational.toml"


class AttitudeGPRational(GateProgressController):
    """MPPI mainly on the gate progress with h = (1 - r^2) / (1 + r^2), in the MPCC++ tunnel."""

    PARAMS_FILE = PARAMS_FILE
