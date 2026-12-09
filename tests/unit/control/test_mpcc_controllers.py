from pathlib import Path

import numpy as np
import pytest

from lsy_drone_racing.control.attitude_mppi_mpcc_pmm import AttitudeMPPIMPCCPMM
from lsy_drone_racing.control.attitude_mppi_mpcc_pp import AttitudeMPPIMPCCPP
from lsy_drone_racing.control.attitude_mppi_mpcc_pp_feedback import AttitudeMPPIMPCCPPFeedback
from lsy_drone_racing.control.attitude_mppi_mpcc_pp_pd import AttitudeMPPIMPCCPPPD
from lsy_drone_racing.control.attitude_mppi_mpcc_pp_spline import AttitudeMPPIMPCCPPSpline
from lsy_drone_racing.control.attitude_mppi_mpcc_pp_spline_tuned import (
    AttitudeMPPIMPCCPPSplineTuned,
)
from lsy_drone_racing.control.planner.pmm import PMM_CLI_PATH
from lsy_drone_racing.utils import load_config

REAL_TRACK = Path(__file__).parents[3] / "config" / "real_track.toml"


def real_track_obs() -> dict:
    """Initial observation on the nominal real track, with the drone hovering at the start."""
    config = load_config(REAL_TRACK)
    track = config.env.track
    yaws = [gate["rpy"][2] for gate in track.gates]
    sequence = np.array(track.gate_order)
    return {
        "pos": np.array([0.5, -1.0, 0.3]),
        "quat": np.array([0.0, 0.0, 0.0, 1.0]),
        "vel": np.zeros(3),
        "ang_vel": np.zeros(3),
        "gates_pos": np.array([gate["pos"] for gate in track.gates]),
        "gates_quat": np.array([[0.0, 0.0, np.sin(y / 2), np.cos(y / 2)] for y in yaws]),
        "gates_visited": np.zeros(len(yaws), dtype=bool),
        "obstacles_pos": np.array([obstacle["pos"] for obstacle in track.obstacles]),
        "obstacles_visited": np.zeros(len(track.obstacles), dtype=bool),
        "gate_sequence": np.abs(sequence) - 1,
        "gate_sequence_direction": np.sign(sequence),
        "n_gates_passed": 0,
    }


@pytest.mark.integration
@pytest.mark.skipif(not PMM_CLI_PATH.is_file(), reason="pmm_cli is not built")
@pytest.mark.parametrize(
    "controller_cls",
    [
        AttitudeMPPIMPCCPMM,
        AttitudeMPPIMPCCPP,
        AttitudeMPPIMPCCPPSpline,
        AttitudeMPPIMPCCPPSplineTuned,
        AttitudeMPPIMPCCPPFeedback,
        AttitudeMPPIMPCCPPPD,
    ],
)
def test_controller_computes_a_finite_command_on_the_real_track(controller_cls: type):
    # Builds the controller, which compiles and runs the MPPI update once, and steps it once
    config = load_config(REAL_TRACK)
    obs = real_track_obs()
    controller = controller_cls(obs, {}, config)
    action = controller.compute_control(obs)
    assert action.shape == (4,)
    assert np.all(np.isfinite(action))
