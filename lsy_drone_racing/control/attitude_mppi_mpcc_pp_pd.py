"""MPCC++ along `SplinePlanner`'s path, sampling offsets around a PD path follower.

`AttitudeMPPIMPCCPPSpline` with the optimizer of `mpcc/pd_mpcc.py`: the MPPI samples are offsets
added to the commands of the longer-horizon MPPI's PD path follower (`mppi/feedback.py`), instead
of open-loop commands. Horizon, progress, cost and the tuned weights are those of
`attitude_mppi_mpcc_pp_spline_tuned.py`. Its parameters are in
`config/controllers/attitude_mppi_mpcc_pp_pd.toml`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from lsy_drone_racing.control.attitude_mppi_mpcc_pp import (
    CARRY_WINDOW,
    GATE_MARGIN,
    PROGRESS_WINDOW,
)
from lsy_drone_racing.control.attitude_mppi_mpcc_pp_spline import AttitudeMPPIMPCCPPSpline
from lsy_drone_racing.control.mpcc.config import CONFIG_DIR, PDMPCCPPParams
from lsy_drone_racing.control.mpcc.cost_pp import CorridorObjective
from lsy_drone_racing.control.mpcc.pd_mpcc import PDMPPIMPCC

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    from lsy_drone_racing.control.planner.interface import GatePathPlanner

PARAMS_FILE = CONFIG_DIR / "attitude_mppi_mpcc_pp_pd.toml"  # The controller's parameters


class AttitudeMPPIMPCCPPPD(AttitudeMPPIMPCCPPSpline):
    """MPPI on the MPCC++ cost along `SplinePlanner`'s path, sampling around a PD path follower."""

    PARAMS_FILE = PARAMS_FILE
    PARAMS_SCHEMA = PDMPCCPPParams

    @staticmethod
    def make_mpcc(
        obs: dict[str, NDArray[np.floating]],
        config: dict,
        planner: GatePathPlanner,
        params: PDMPCCPPParams,
    ) -> PDMPPIMPCC:
        """Create the optimizer that samples around the PD path follower, `PDMPPIMPCC`.

        Args:
            obs: The initial observation of the environment's state.
            config: The race configuration.
            planner: Planner of the path that the tunnel surrounds.
            params: The controller's parameters.

        Returns:
            The optimizer.
        """
        return PDMPPIMPCC(
            obs,
            config,
            planner,
            CorridorObjective(config, planner, params),
            params,
            carry_window=CARRY_WINDOW,
            gate_margin=GATE_MARGIN,
            progress_window=PROGRESS_WINDOW,
        )
