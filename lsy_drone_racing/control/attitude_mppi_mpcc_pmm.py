"""MPPI contouring controller (`mpcc/mppi_mpcc.py`) following a minimum-time PMM path.

Rollouts that cross the plane of one of the next gates outside its opening count as crashed, and
passing a gate through its opening is rewarded (`mppi_mpcc.gate_crossing_events`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from lsy_drone_racing.control import Controller
from lsy_drone_racing.control.mpcc.mppi_mpcc import MPPIMPCC, ContouringObjective, ContouringParams
from lsy_drone_racing.control.planner.pmm import PMMPlanner

# Extra radius in meters in the rollouts' gate contact check: the corners of the drone's collision
# box reach 0.099 m horizontally, beyond its 0.086 m collision sphere
GATE_MARGIN = 0.02
# Planning steps, 0.6 s at 50 Hz. With 0.4 s, the drone brakes too late for the gates behind tight
# turns and crashes or leaves the safety limits; 0.7 s is no better than 0.6 s.
HORIZON = 30
# Parameters of this controller that differ from the defaults of `ContouringParams`, see
# `ContouringParams.from_overrides`. They come from `scripts/tune_mpcc.py` on
# `config/real_track.toml` and are kept at full precision: the closed loop amplifies even
# rounding-level changes of the weights into different flights.
TUNED_OVERRIDES = {
    "q_nom": 443.5394824672114,
    "q_wp": 192.98518307862363,
    "q_lag": 440.96823863390296,
    "mu": 14.097345576072115,
    "a_lat": 15.78262007536624,
    "a_brake": 7.148090149492958,
    "v_slow": 3.3215502023279693,
    "w_obs": 10.299114836324451,
    "w_crash": 3658.0111210682126,
    "w_gate_pass": 500.0,
    "r_du": [2.767785149310808] * 4,
}

if TYPE_CHECKING:
    from collections.abc import Mapping

    import numpy as np
    from crazyflow import Sim
    from numpy.typing import NDArray


def default_params(overrides: Mapping[str, Any] | None = None) -> ContouringParams:
    """The controller's parameters: `TUNED_OVERRIDES` and then the given overrides.

    Args:
        overrides: Parameters by name that replace the controller's defaults.

    Returns:
        The parameters.
    """
    merged = dict(TUNED_OVERRIDES)
    merged.update(overrides or {})
    return ContouringParams.from_overrides(merged)


class AttitudeMPPIMPCCPMM(Controller):
    """MPPI on the contouring cost, following the path of `PMMPlanner`."""

    def __init__(self, obs: dict[str, NDArray[np.floating]], info: dict, config: dict):
        """Initialize the controller.

        Args:
            obs: The initial observation of the environment's state.
            info: Additional environment information from the reset.
            config: The race configuration. An optional `config.controller.params` overrides
                parameters by name, see `ContouringParams.from_overrides`. Only tuning scripts set
                it, in memory.
        """
        super().__init__(obs, info, config)
        params = default_params(config.controller.get("params", {}))
        self._mpcc = MPPIMPCC(
            obs,
            config,
            PMMPlanner(obs, config),
            ContouringObjective(params),
            gate_margin=GATE_MARGIN,
            horizon=HORIZON,
            collision_weights=params.collision_weights,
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
