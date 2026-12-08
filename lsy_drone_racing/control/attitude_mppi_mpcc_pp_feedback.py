"""MPCC++ with feedback sampling on non-uniform time grids, along `SplinePlanner`'s path.

`AttitudeMPPIMPCCPPSpline` with the optimizer of `mpcc/feedback_mpcc.py`: the MPPI samples are
offsets around a tracking controller that pursues each sample's own progress, over a horizon of 1
to 3 s instead of 0.6 s. Its parameters are in
`config/controllers/attitude_mppi_mpcc_pp_feedback.toml`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from lsy_drone_racing.control.attitude_mppi_mpcc_pp import (
    CARRY_WINDOW,
    GATE_MARGIN,
    PROGRESS_WINDOW,
)
from lsy_drone_racing.control.attitude_mppi_mpcc_pp_spline import AttitudeMPPIMPCCPPSpline
from lsy_drone_racing.control.mpcc.config import CONFIG_DIR, FeedbackMPCCPPParams
from lsy_drone_racing.control.mpcc.cost_pp import CorridorObjective
from lsy_drone_racing.control.mpcc.feedback_mpcc import FeedbackMPPIMPCC

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    from lsy_drone_racing.control.planner.interface import GatePathPlanner

PARAMS_FILE = CONFIG_DIR / "attitude_mppi_mpcc_pp_feedback.toml"  # The controller's parameters


class AttitudeMPPIMPCCPPFeedback(AttitudeMPPIMPCCPPSpline):
    """MPPI with feedback rollouts on the MPCC++ cost along `SplinePlanner`'s path."""

    PARAMS_FILE = PARAMS_FILE
    PARAMS_SCHEMA = FeedbackMPCCPPParams

    @staticmethod
    def make_mpcc(
        obs: dict[str, NDArray[np.floating]],
        config: dict,
        planner: GatePathPlanner,
        params: FeedbackMPCCPPParams,
    ) -> FeedbackMPPIMPCC:
        """Create the optimizer with feedback rollouts, `FeedbackMPPIMPCC`.

        Args:
            obs: The initial observation of the environment's state.
            config: The race configuration.
            planner: Planner of the path that the tunnel surrounds.
            params: The controller's parameters.

        Returns:
            The optimizer.
        """
        return FeedbackMPPIMPCC(
            obs,
            config,
            planner,
            CorridorObjective(config, planner, params),
            params,
            carry_window=CARRY_WINDOW,
            gate_margin=GATE_MARGIN,
            progress_window=PROGRESS_WINDOW,
        )
