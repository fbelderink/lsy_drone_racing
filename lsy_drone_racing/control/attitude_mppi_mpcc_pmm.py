"""MPPI contouring controller (`mpcc/mppi_mpcc.py`) following a minimum-time PMM path.

Rollouts that cross the plane of one of the next gates outside its opening count as crashed, and
passing a gate through its opening is rewarded (`mppi_mpcc.gate_crossing_events`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from lsy_drone_racing.control import Controller
from lsy_drone_racing.control.mpcc.config import CONFIG_DIR, ContouringParams, load_params
from lsy_drone_racing.control.mpcc.mppi_mpcc import MPPIMPCC, ContouringObjective
from lsy_drone_racing.control.planner.pmm import PMMPlanner

# Extra radius in meters in the rollouts' gate contact check: the corners of the drone's collision
# box reach 0.099 m horizontally, beyond its 0.086 m collision sphere
GATE_MARGIN = 0.02
PARAMS_FILE = CONFIG_DIR / "attitude_mppi_mpcc_pmm.toml"  # The controller's tuned parameters

if TYPE_CHECKING:
    from collections.abc import Mapping

    import numpy as np
    from crazyflow import Sim
    from numpy.typing import NDArray


def default_params(overrides: Mapping[str, Any] | None = None) -> ContouringParams:
    """The controller's parameters: `PARAMS_FILE` and then the given overrides.

    Args:
        overrides: Parameters by name that replace the values of `PARAMS_FILE`, see
            `mpcc/config.load_params`.

    Returns:
        The parameters.
    """
    return load_params(ContouringParams, PARAMS_FILE, overrides)


class AttitudeMPPIMPCCPMM(Controller):
    """MPPI on the contouring cost, following the path of `PMMPlanner`."""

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
        params = default_params(config.controller.get("params", {}))
        self._mpcc = MPPIMPCC(
            obs,
            config,
            PMMPlanner(obs, config),
            ContouringObjective(params),
            horizon=params.horizon,
            collision=params.collision,
            sampling=params.sampling,
            visualization=params.visualization,
            gate_margin=GATE_MARGIN,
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
        """Draw the planned path, the sampled rollouts and the mean path."""
        self._mpcc.render(sim)
