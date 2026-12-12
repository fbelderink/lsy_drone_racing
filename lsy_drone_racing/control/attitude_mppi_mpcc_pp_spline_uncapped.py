"""MPCC++ on the team's spline path without the curvature speed cap, with 15 MPPI iterations.

`AttitudeMPPIMPCCPPSpline` with the parameters of
`config/controllers/attitude_mppi_mpcc_pp_spline_uncapped.toml`: the tuned parameters of
`attitude_mppi_mpcc_pp_spline_tuned.py`, but with infinite `a_lat` and `a_brake`, so the progress
speed is not capped in turns, and 15 MPPI iterations of 2048 samples per control step.
"""

from __future__ import annotations

from lsy_drone_racing.control.attitude_mppi_mpcc_pp_spline import AttitudeMPPIMPCCPPSpline
from lsy_drone_racing.control.mpcc.config import CONFIG_DIR

# The controller's parameters
PARAMS_FILE = CONFIG_DIR / "attitude_mppi_mpcc_pp_spline_uncapped.toml"


class AttitudeMPPIMPCCPPSplineUncapped(AttitudeMPPIMPCCPPSpline):
    """MPPI on the MPCC++ cost along `SplinePlanner`'s path, without the curvature speed cap."""

    PARAMS_FILE = PARAMS_FILE
