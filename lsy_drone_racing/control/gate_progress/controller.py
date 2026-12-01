"""Base controller of the gate progress controllers: MPPI on `GateProgressObjective`.

The controller files `attitude_gp_*.py` and `attitude_gp_pp_*.py` only choose the shape function
and how much of the MPCC++ lag and contour cost is kept. Everything else is set up as in MPCC++
(`attitude_mppi_mpcc_pp.py`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from lsy_drone_racing.control import Controller
from lsy_drone_racing.control.attitude_mppi_mpcc_pp import (
    CARRY_WINDOW,
    GATE_MARGIN,
    PROGRESS_WINDOW,
)
from lsy_drone_racing.control.gate_progress.objective import (
    GateProgressObjective,
    GateProgressParams,
)
from lsy_drone_racing.control.mpcc.mppi_mpcc import MPPIMPCC
from lsy_drone_racing.control.planner.centerline import CenterlinePlanner

if TYPE_CHECKING:
    import numpy as np
    from crazyflow import Sim
    from numpy.typing import NDArray


class GateProgressController(Controller):
    """MPPI on the MPCC++ cost plus the dense gate progress reward.

    Subclasses set SHAPE (a key of `gate_progress.shape.SHAPES`), TRACKING_SCALE (factor on the
    lag and contour weights) and optionally TUNED_OVERRIDES (parameters by name that replace the
    defaults, see `GateProgressParams.from_overrides`).
    """

    SHAPE: str
    TRACKING_SCALE: float
    TUNED_OVERRIDES: dict = {}

    def __init__(self, obs: dict[str, NDArray[np.floating]], info: dict, config: dict):
        """Initialize the controller.

        Args:
            obs: The initial observation of the environment's state.
            info: Additional environment information from the reset.
            config: The race configuration. An optional `config.controller.params` overrides
                parameters by name after TUNED_OVERRIDES, see `GateProgressParams.from_overrides`.
                Only tuning scripts set it, in memory.
        """
        super().__init__(obs, info, config)
        # The config turns a params dict into a ConfigDict
        overrides = self.TUNED_OVERRIDES | dict(config.controller.get("params", {}))
        params = GateProgressParams.from_overrides(overrides, self.SHAPE, self.TRACKING_SCALE)
        planner = CenterlinePlanner(obs, config)
        self._mpcc = MPPIMPCC(
            obs,
            config,
            planner,
            GateProgressObjective(obs, config, planner, params),
            carry_window=CARRY_WINDOW,
            gate_margin=GATE_MARGIN,
            progress_window=PROGRESS_WINDOW,
            horizon=params.pp.horizon,
            collision_weights=params.pp.collision_weights,
            gate_crossings=True,
            sampling=params.pp.sampling,
        )

    def compute_control(
        self, obs: dict[str, NDArray[np.floating]], info: dict | None = None
    ) -> NDArray[np.floating]:
        """Compute the next roll, pitch, yaw and collective thrust command.

        Args:
            obs: The current observation of the environment.
            info: Optional additional information as a dictionary.

        Returns:
            The command [roll, pitch, yaw, thrust] as a numpy array.
        """
        return self._mpcc.compute_control(obs)

    def step_callback(
        self,
        action: NDArray[np.floating],
        obs: dict[str, NDArray[np.floating]],
        reward: float,
        terminated: bool,
        truncated: bool,
        info: dict,
    ) -> bool:
        """Check whether the path's end is reached or all gates are passed.

        Returns:
            True if the controller is finished, False otherwise.
        """
        return self._mpcc.is_finished(obs)

    def render_callback(self, sim: Sim):
        """Draw the centerline, the sampled rollouts and the mean path."""
        self._mpcc.render(sim)
