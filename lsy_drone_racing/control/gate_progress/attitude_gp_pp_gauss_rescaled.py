"""Gate progress controller with the rescaled Gaussian shape on the full MPCC++ cost.

See `gate_progress/controller.py`. The parameters are in
`config/controllers/attitude_gp_pp_gauss_rescaled.toml`.
"""

from __future__ import annotations

from lsy_drone_racing.control.gate_progress.controller import GateProgressController
from lsy_drone_racing.control.mpcc.config import CONFIG_DIR

PARAMS_FILE = CONFIG_DIR / "attitude_gp_pp_gauss_rescaled.toml"


class AttitudeGPPPGaussRescaled(GateProgressController):
    """MPPI on the MPCC++ cost plus the gate progress with the rescaled Gaussian shape."""

    PARAMS_FILE = PARAMS_FILE
