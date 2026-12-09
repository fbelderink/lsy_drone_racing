"""Base controller of the gate progress controllers without a reference: MPPI on `noref.py`.

The controller files `attitude_gp_noref_*.py` only name their parameter file in
`config/controllers/`, which chooses the shape function.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from lsy_drone_racing.control import Controller
from lsy_drone_racing.control.gate_progress.noref import NoRefMPPI, NoRefParams
from lsy_drone_racing.control.mpcc.config import load_params

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    import numpy as np
    from crazyflow import Sim
    from numpy.typing import NDArray


def load_noref_params(path: Path, overrides: Mapping[str, Any] | None = None) -> NoRefParams:
    """Load a controller's parameters from its TOML file and apply overrides by name.

    Args:
        path: The controller's TOML file in `config/controllers/`.
        overrides: Parameters by name that replace the file's values, see
            `mpcc/config.load_params`.

    Returns:
        The parameters.
    """
    return load_params(NoRefParams, path, overrides)


class NoRefGateProgressController(Controller):
    """MPPI on the dense gate progress reward without a reference path or tunnel.

    Subclasses set PARAMS_FILE, their parameter file in `config/controllers/`.
    """

    PARAMS_FILE: Path

    def __init__(self, obs: dict[str, NDArray[np.floating]], info: dict, config: dict):
        """Initialize the controller.

        Args:
            obs: The initial observation of the environment's state.
            info: Additional environment information from the reset.
            config: The race configuration. An optional `config.controller.params` overrides
                parameters of PARAMS_FILE by name, see `mpcc/config.load_params`. Only tuning
                scripts set it, in memory.
        """
        super().__init__(obs, info, config)
        overrides = config.controller.get("params", {})
        self._mppi = NoRefMPPI(obs, config, load_noref_params(self.PARAMS_FILE, overrides))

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
        return self._mppi.compute_control(obs)

    def step_callback(
        self,
        action: NDArray[np.floating],
        obs: dict[str, NDArray[np.floating]],
        reward: float,
        terminated: bool,
        truncated: bool,
        info: dict,
    ) -> bool:
        """Check whether all gates are passed.

        Returns:
            True if the controller is finished, False otherwise.
        """
        return int(obs["n_gates_passed"]) == len(obs["gate_sequence"])

    def render_callback(self, sim: Sim):
        """Draw the sampled rollouts, the mean path and the perception."""
        self._mppi.render(sim)
