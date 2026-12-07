"""MPCC++ on the team's spline path with the sampling of `attitude_mppi.py`.

`AttitudeMPPIMPCCPPSpline` with the horizon, sample count, command noise and target effective
sample size of `config/controllers/attitude_mppi.toml`. The MPCC++ parameters that depend on the
command noise are rescaled to it, see `config/controllers/attitude_mppi_mpcc_pp_spline_shared.toml`.
"""

from __future__ import annotations

from lsy_drone_racing.control.attitude_mppi_mpcc_pp_spline import AttitudeMPPIMPCCPPSpline
from lsy_drone_racing.control.mpcc.config import CONFIG_DIR

PARAMS_FILE = CONFIG_DIR / "attitude_mppi_mpcc_pp_spline_shared.toml"


class AttitudeMPPIMPCCPPSplineShared(AttitudeMPPIMPCCPPSpline):
    """MPPI on the MPCC++ cost along `SplinePlanner`'s path, sampled like `attitude_mppi.py`."""

    PARAMS_FILE = PARAMS_FILE
