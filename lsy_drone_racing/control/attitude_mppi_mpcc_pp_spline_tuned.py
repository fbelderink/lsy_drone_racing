"""MPCC++ on the team's spline path with parameters tuned for it.

`AttitudeMPPIMPCCPPSpline` with the parameters of
`config/controllers/attitude_mppi_mpcc_pp_spline_tuned.toml`, which `scripts/tune_mpcc.py` (search
space "pp_spline") tuned on this controller's path instead of MPCC++'s centerline.
"""

from __future__ import annotations

from lsy_drone_racing.control.attitude_mppi_mpcc_pp_spline import AttitudeMPPIMPCCPPSpline
from lsy_drone_racing.control.mpcc.config import CONFIG_DIR

PARAMS_FILE = CONFIG_DIR / "attitude_mppi_mpcc_pp_spline_tuned.toml"  # The controller's parameters


class AttitudeMPPIMPCCPPSplineTuned(AttitudeMPPIMPCCPPSpline):
    """MPPI on the MPCC++ cost along `SplinePlanner`'s path, with parameters tuned for it."""

    PARAMS_FILE = PARAMS_FILE
