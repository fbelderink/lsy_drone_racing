"""MPCC++ on the team's spline path: `AttitudeMPPIMPCCPP` with `SplinePlanner` as its planner.

The tunnel surrounds the path of `planner/high_level_planner.SplinePlanner` (the planner of
`attitude_mppi.py`) instead of the centerline of `planner/centerline.py`. All other parts are those
of MPCC++; the parameters are in `config/controllers/attitude_mppi_mpcc_pp_spline.toml`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from lsy_drone_racing.control.attitude_mppi_mpcc_pp import AttitudeMPPIMPCCPP
from lsy_drone_racing.control.mpcc.config import CONFIG_DIR
from lsy_drone_racing.control.planner.high_level_planner import SplinePlanner

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    from lsy_drone_racing.control.planner.reference import ProgressReference

PARAMS_FILE = CONFIG_DIR / "attitude_mppi_mpcc_pp_spline.toml"  # The controller's parameters


class SplineGatePlanner:
    """`SplinePlanner` that also gives the gate crossings of its path, see `GatePathPlanner`."""

    # The spline keeps its start point when gates or obstacles are revealed
    starts_at_drone = False

    def __init__(self, obs: dict[str, NDArray[np.floating]], config: dict):
        """Initialize the planner.

        Args:
            obs: The initial observation of the environment's state.
            config: The race configuration.
        """
        self._planner = SplinePlanner(obs, config)
        self.gate_progress = None  # Set by every `plan` call

    def plan(self, obs: dict[str, NDArray[np.floating]]) -> tuple[ProgressReference, bool]:
        """Return `SplinePlanner`'s path and update the gate crossings to it.

        Args:
            obs: The current observation of the environment.

        Returns:
            The current path and whether it differs from the path of the previous call.
        """
        reference, changed = self._planner.plan(obs)
        self.gate_progress = reference.gate_s
        return reference, changed


class AttitudeMPPIMPCCPPSpline(AttitudeMPPIMPCCPP):
    """MPPI on the MPCC++ cost, following the path of `SplinePlanner`."""

    PARAMS_FILE = PARAMS_FILE

    @staticmethod
    def make_planner(obs: dict[str, NDArray[np.floating]], config: dict) -> SplineGatePlanner:
        """Create `SplineGatePlanner`.

        Args:
            obs: The initial observation of the environment's state.
            config: The race configuration.

        Returns:
            The planner.
        """
        return SplineGatePlanner(obs, config)
