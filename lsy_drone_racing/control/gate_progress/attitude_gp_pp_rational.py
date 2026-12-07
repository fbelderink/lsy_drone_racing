"""Gate progress controller with the rational shape on the full MPCC++ cost.

See `gate_progress/controller.py`. The parameters are in
`config/controllers/attitude_gp_pp_rational.toml`.
"""

from __future__ import annotations

from lsy_drone_racing.control.gate_progress.controller import GateProgressController
from lsy_drone_racing.control.mpcc.config import CONFIG_DIR

PARAMS_FILE = CONFIG_DIR / "attitude_gp_pp_rational.toml"


class AttitudeGPPPRational(GateProgressController):
    """MPPI on the MPCC++ cost plus the gate progress with h = (1 - r^2) / (1 + r^2)."""

    PARAMS_FILE = PARAMS_FILE
