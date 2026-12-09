"""Gate progress controller with the rational shape, without a reference path or tunnel.

See `gate_progress/noref.py`. The parameters are in
`config/controllers/attitude_gp_noref_rational.toml`.
"""

from __future__ import annotations

from lsy_drone_racing.control.gate_progress.noref_controller import NoRefGateProgressController
from lsy_drone_racing.control.mpcc.config import CONFIG_DIR

PARAMS_FILE = CONFIG_DIR / "attitude_gp_noref_rational.toml"


class AttitudeGPNoRefRational(NoRefGateProgressController):
    """MPPI on the gate progress with the rational shape alone."""

    PARAMS_FILE = PARAMS_FILE
