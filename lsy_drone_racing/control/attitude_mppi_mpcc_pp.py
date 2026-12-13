"""MPCC++ controller: MPPI (`mpcc/mppi_mpcc.py`) on the MPCC++ cost (`mpcc/cost_pp.py`).

The drone follows the path of `planner/high_level_planner.SplinePlanner` (the planner of
`attitude_mppi.py`) within a tunnel that narrows at the gates (`mpcc/corridor.py`). Rollouts that
cross the plane of one of the next gates outside its opening count as crashed, and passing a gate
through its opening is rewarded (`mppi_mpcc.gate_crossing_events`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from lsy_drone_racing.control import Controller
from lsy_drone_racing.control.mpcc.config import CONFIG_DIR, MPCCPPParams, load_params
from lsy_drone_racing.control.mpcc.cost_pp import CorridorObjective
from lsy_drone_racing.control.mpcc.mppi_mpcc import MPPIMPCC
from lsy_drone_racing.control.planner.high_level_planner import SplinePlanner

# Window in meters (behind, ahead) around the old progress in which the progress is searched on a
# rebuilt path. Rebuilds start at the same point and change the arc length near the drone by a few
# decimeters, while a global search can jump to another section where the track crosses itself.
CARRY_WINDOW = (0.5, 1.0)
# Extra radius in meters in the rollouts' gate contact check: the corners of the drone's collision
# box reach 0.099 m horizontally, beyond its 0.086 m collision sphere. MPCC++ flies close to gate
# frames, so the difference matters.
GATE_MARGIN = 0.02
# Window in meters (behind, ahead) around the predicted progress in which the progress is measured.
# Far ahead, since the drone may cut a corner of the path, e.g. on the other side of a pole,
# where a narrow window only finds a nearby local minimum of the distance. Jumps past a gate are
# prevented by `CorridorObjective.max_progress`.
PROGRESS_WINDOW = (0.2, 1.0)
PARAMS_FILE = CONFIG_DIR / "attitude_mppi_mpcc_pp.toml"  # The controller's tuned parameters

if TYPE_CHECKING:
    from collections.abc import Mapping

    import numpy as np
    from crazyflow import Sim
    from numpy.typing import NDArray

    from lsy_drone_racing.control.planner.reference import ProgressReference


def default_params(overrides: Mapping[str, Any] | None = None) -> MPCCPPParams:
    """The controller's parameters: `PARAMS_FILE` and then the given overrides.

    Args:
        overrides: Parameters by name that replace the values of `PARAMS_FILE`, see
            `mpcc/config.load_params`.

    Returns:
        The parameters.
    """
    return load_params(MPCCPPParams, PARAMS_FILE, overrides)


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


class AttitudeMPPIMPCCPP(Controller):
    """MPPI on the MPCC++ cost, following the path of `SplinePlanner`."""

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
        params = load_params(MPCCPPParams, PARAMS_FILE, config.controller.get("params", {}))
        planner = SplineGatePlanner(obs, config)
        self._mpcc = MPPIMPCC(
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
        """Draw the path, the sampled rollouts and the mean path."""
        self._mpcc.render(sim)
