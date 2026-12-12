"""MPCC++ on the team's spline path with fixed collision weights and the other weights tuned.

`AttitudeMPPIMPCCPPSpline` with the parameters of
`config/controllers/attitude_mppi_mpcc_pp_spline_retuned.toml`. The tunnel, obstacle, crash and
gate weights are fixed; `scripts/tune_mpcc.py tune-alternating` (search space "pp_spline_retune")
tunes the cost and sampling parameters in turns.
"""

from __future__ import annotations

from lsy_drone_racing.control.attitude_mppi_mpcc_pp_spline import AttitudeMPPIMPCCPPSpline
from lsy_drone_racing.control.mpcc.config import CONFIG_DIR

# The controller's parameters
PARAMS_FILE = CONFIG_DIR / "attitude_mppi_mpcc_pp_spline_retuned.toml"


class AttitudeMPPIMPCCPPSplineRetuned(AttitudeMPPIMPCCPPSpline):
    """MPPI on the MPCC++ cost along `SplinePlanner`'s path, with fixed collision weights."""

    PARAMS_FILE = PARAMS_FILE
