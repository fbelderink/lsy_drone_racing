from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as R

from lsy_drone_racing.control.attitude_mppi_mpcc_pp_spline import SplineGatePlanner
from lsy_drone_racing.control.planner.reference import ProgressReference

CONFIG = SimpleNamespace(sim=SimpleNamespace(drone="cf21B_500"))
GATES_POS = np.array([[0.5, 0.0, 1.0], [1.0, -1.5, 1.2], [-0.5, -1.0, 1.0]])
GATES_NORMALS = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [-1.0, 0.0, 0.0]])


def track_obs(gate_1_pos: list[float] | None = None, visited: list[bool] | None = None) -> dict:
    """Two gates: one facing +x, one facing +y passed backwards (towards -y), and a far pole."""
    gates_pos = np.array([[1.0, 0.0, 1.0], gate_1_pos or [3.0, 2.0, 1.2]])
    return {
        "pos": np.array([-1.0, 0.0, 0.5]),
        "gates_pos": gates_pos,
        "gates_quat": R.from_euler("z", [[0.0], [np.pi / 2]]).as_quat(),
        "gates_visited": np.array(visited or [False, False]),
        "gate_sequence": np.array([0, 1]),
        "gate_sequence_direction": np.array([1, -1]),
        "obstacles_pos": np.array([[10.0, 10.0, 1.55]]),
        "obstacles_visited": np.array([False]),
        "n_gates_passed": 0,
    }


@pytest.mark.unit
def test_gate_s_is_the_progress_at_the_gate_centers():
    reference = ProgressReference.initial_reference(
        np.array([-1.5, 1.0, 0.1]), GATES_POS, GATES_NORMALS
    )
    np.testing.assert_allclose(reference(reference.s_gates), GATES_POS, atol=1e-6)
    # Extra knots between the gates do not count as gates
    s_extra = 0.5 * (reference.s_gates[0] + reference.s_gates[1])
    with_extra = reference.update_extras(
        np.array([s_extra]),
        reference(np.array([s_extra])) + [0.0, 0.0, 0.1],
        reference(np.array([s_extra]), nu=1),
        np.zeros((1, 3)),
    )
    assert len(with_extra.s_knots) == len(reference.s_knots) + 1
    np.testing.assert_allclose(with_extra(with_extra.s_gates), GATES_POS, atol=1e-6)


@pytest.mark.unit
def test_spline_gate_planner_gives_the_gate_crossings_of_its_path():
    planner = SplineGatePlanner(track_obs(), CONFIG)
    assert not planner.starts_at_drone
    reference, changed = planner.plan(track_obs())
    assert changed
    np.testing.assert_allclose(
        reference(planner.gate_progress), track_obs()["gates_pos"], atol=1e-6
    )
    # Gate 1 is passed backwards, along -y
    tangent = reference(planner.gate_progress[1], nu=1)
    assert tangent[1] < -0.9
    # Nothing revealed: the same path
    assert planner.plan(track_obs()) == (reference, False)


@pytest.mark.unit
def test_spline_gate_planner_follows_a_revealed_gate():
    planner = SplineGatePlanner(track_obs(), CONFIG)
    first, _ = planner.plan(track_obs())
    moved = track_obs(gate_1_pos=[3.1, 2.0, 1.1], visited=[False, True])
    reference, changed = planner.plan(moved)
    assert changed
    np.testing.assert_allclose(reference(planner.gate_progress[1]), [3.1, 2.0, 1.1], atol=1e-6)
    # The start stays fixed
    np.testing.assert_allclose(reference(0.0), first(0.0), atol=1e-9)
