"""MPCC++ controller: MPPI (`mpcc/mppi_mpcc.py`) on the MPCC++ cost (`mpcc/cost_pp.py`).

The drone follows a centerline through the gate centers (`planner/centerline.py`) within a tunnel
that narrows at the gates (`mpcc/corridor.py`). Rollouts that cross the plane of one of the next
gates outside its opening count as crashed, and passing a gate through its opening is rewarded
(`mppi_mpcc.gate_crossing_events`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from lsy_drone_racing.control import Controller
from lsy_drone_racing.control.mpcc.config import CONFIG_DIR, MPCCPPParams, load_params
from lsy_drone_racing.control.mpcc.cost_pp import CorridorObjective
from lsy_drone_racing.control.mpcc.mppi_mpcc import MPPIMPCC
from lsy_drone_racing.control.planner.centerline import CenterlinePlanner

# Window in meters (behind, ahead) around the old progress in which the progress is searched on a
# rebuilt centerline. Rebuilds start at the same point and change the arc length near the drone by a
# few decimeters, while a global search can jump to another section where the track crosses itself.
CARRY_WINDOW = (0.5, 1.0)
# Extra radius in meters in the rollouts' gate contact check: the corners of the drone's collision
# box reach 0.099 m horizontally, beyond its 0.086 m collision sphere. MPCC++ flies close to gate
# frames, so the difference matters.
GATE_MARGIN = 0.02
# Window in meters (behind, ahead) around the predicted progress in which the progress is measured.
# Far ahead, since the drone may cut a corner of the centerline, e.g. on the other side of a pole,
# where a narrow window only finds a nearby local minimum of the distance. Jumps past a gate are
# prevented by `CorridorObjective.max_progress`.
PROGRESS_WINDOW = (0.2, 1.0)
PARAMS_FILE = CONFIG_DIR / "attitude_mppi_mpcc_pp.toml"  # The controller's tuned parameters

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    import numpy as np
    from crazyflow import Sim
    from numpy.typing import NDArray

    from lsy_drone_racing.control.planner.interface import GatePathPlanner


def default_params(overrides: Mapping[str, Any] | None = None) -> MPCCPPParams:
    """The controller's parameters: `PARAMS_FILE` and then the given overrides.

    Args:
        overrides: Parameters by name that replace the values of `PARAMS_FILE`, see
            `mpcc/config.load_params`.

    Returns:
        The parameters.
    """
    return load_params(MPCCPPParams, PARAMS_FILE, overrides)


class AttitudeMPPIMPCCPP(Controller):
    """MPPI on the MPCC++ cost, following the centerline of `CenterlinePlanner`."""

    PARAMS_FILE: Path = PARAMS_FILE  # The parameter file, which subclasses may replace
    PARAMS_SCHEMA: type[MPCCPPParams] = MPCCPPParams  # Its schema, which subclasses may extend

    def __init__(self, obs: dict[str, NDArray[np.floating]], info: dict, config: dict):
        """Initialize the controller.

        Args:
            obs: The initial observation of the environment's state.
            info: Additional environment information from the reset.
            config: The race configuration. An optional `config.controller.params` overrides
                parameters by name, see `mpcc/config.load_params`. Only tuning scripts set it, in
                memory.
        """
        super().__init__(obs, info, config)
        overrides = config.controller.get("params", {})
        params = load_params(self.PARAMS_SCHEMA, self.PARAMS_FILE, overrides)
        planner = self.make_planner(obs, config)
        self._mpcc = self.make_mpcc(obs, config, planner, params)

    @staticmethod
    def make_mpcc(
        obs: dict[str, NDArray[np.floating]],
        config: dict,
        planner: GatePathPlanner,
        params: MPCCPPParams,
    ) -> MPPIMPCC:
        """Create the MPPI optimizer on the MPCC++ objective: `MPPIMPCC`.

        Args:
            obs: The initial observation of the environment's state.
            config: The race configuration.
            planner: Planner of the path that the tunnel surrounds.
            params: The controller's parameters.

        Returns:
            The optimizer.
        """
        return MPPIMPCC(
            obs,
            config,
            planner,
            CorridorObjective(config, planner, params),
            horizon=params.horizon,
            collision=params.collision,
            sampling=params.sampling,
            visualization=params.visualization,
            carry_window=CARRY_WINDOW,
            gate_margin=GATE_MARGIN,
            progress_window=PROGRESS_WINDOW,
            gate_crossings=True,
        )

    @staticmethod
    def make_planner(obs: dict[str, NDArray[np.floating]], config: dict) -> GatePathPlanner:
        """Create the planner of the path that the tunnel surrounds: `CenterlinePlanner`.

        Args:
            obs: The initial observation of the environment's state.
            config: The race configuration.

        Returns:
            The planner.
        """
        return CenterlinePlanner(obs, config)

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
