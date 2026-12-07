from pathlib import Path

import numpy as np
import pytest

from lsy_drone_racing.control.mpcc.path import (
    N_PATH_POINTS,
    carry_progress,
    closest_progress,
    path_from_reference,
)
from lsy_drone_racing.control.planner.pmm import (
    PMM_CLI_PATH,
    PMMPlanner,
    clear_of_passed_gate,
    format_cli_input,
    gate_normals,
    gate_waypoints,
    needs_turnaround,
    parse_cli_output,
    reference_from_path,
    run_pmm,
    smooth_path,
    turnaround_waypoint,
)
from lsy_drone_racing.utils import load_config

REAL_TRACK = Path(__file__).parents[3] / "config" / "real_track.toml"

GATES_POS = np.array([[1.0, 0.0, 1.0], [2.0, 2.0, 1.0]])
GATES_NORMAL = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
SEQUENCE = np.array([0, 1])
FORWARD = np.array([1, 1])


@pytest.mark.unit
def test_gate_normals_is_local_x_axis():
    quat = np.array([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, np.sin(np.pi / 4), np.cos(np.pi / 4)]])
    np.testing.assert_allclose(gate_normals(quat), GATES_NORMAL, atol=1e-12)


@pytest.mark.unit
def test_gate_waypoints_three_points_per_gate_along_normal():
    waypoints, last_direction = gate_waypoints(
        np.zeros(3), GATES_POS, GATES_NORMAL, SEQUENCE, FORWARD, 0, 0.5, offset=0.25
    )
    expected = [
        [0.75, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [1.25, 0.0, 1.0],
        [2.0, 1.75, 1.0],
        [2.0, 2.0, 1.0],
        [2.0, 2.25, 1.0],
    ]
    np.testing.assert_allclose(waypoints, expected)
    np.testing.assert_allclose(last_direction, [0.0, 1.0, 0.0])


@pytest.mark.unit
def test_gate_waypoints_reversed_and_repeated_gates_skip_passed():
    sequence = np.array([0, 1, 0])
    direction = np.array([1, 1, -1])
    waypoints, last_direction = gate_waypoints(
        np.array([2.0, 0.0, 1.0]), GATES_POS, GATES_NORMAL, sequence, direction, 1, 0.5, offset=0.25
    )
    # Gate 1 forward, a turnaround because gate 0 lies behind gate 1, then gate 0 against its
    # normal. The turnaround is beside gate 1 on gate 0's side (-x).
    np.testing.assert_allclose(waypoints[:3, 1], [1.75, 2.0, 2.25])
    np.testing.assert_allclose(waypoints[3], [1.5, 2.5, 1.0])
    np.testing.assert_allclose(waypoints[4:, 0], [1.25, 1.0, 0.75])
    np.testing.assert_allclose(last_direction, [-1.0, 0.0, 0.0])


@pytest.mark.unit
def test_gate_waypoints_drops_before_point_already_behind_drone():
    pos = np.array([0.85, 0.0, 1.0])  # between the before-point and the gate's center
    waypoints, _ = gate_waypoints(
        pos, GATES_POS, GATES_NORMAL, SEQUENCE, FORWARD, 0, 0.5, offset=0.25
    )
    assert len(waypoints) == 5
    np.testing.assert_allclose(waypoints[0], GATES_POS[0])


@pytest.mark.unit
@pytest.mark.parametrize(
    ("next_center", "expected"),
    [
        ([-1.0, 0.0, 2.0], [0.5, 0.0, 1.6]),  # Higher: over the frame
        ([-1.0, -2.0, 1.0], [0.5, -0.6, 1.0]),  # To the right: beside the frame
        ([-1.0, 2.0, 1.0], [0.5, 0.6, 1.0]),  # To the left
        ([-1.0, 0.0, 0.0], [0.5, -0.6, 1.0]),  # Lower: beside, never below the frame
    ],
)
def test_turnaround_waypoint_goes_around_the_frame_towards_the_next_gate(
    next_center: list[float], expected: list[float]
):
    center = np.array([0.0, 0.0, 1.0])
    direction = np.array([1.0, 0.0, 0.0])
    waypoint = turnaround_waypoint(center, direction, np.array(next_center), side_offset=0.6)
    np.testing.assert_allclose(waypoint, expected, atol=1e-12)


@pytest.mark.unit
def test_gate_waypoints_drops_center_point_right_before_the_plane():
    pos = np.array([0.95, 0.0, 1.0])  # 5 cm before the first gate's plane
    waypoints, _ = gate_waypoints(
        pos, GATES_POS, GATES_NORMAL, SEQUENCE, FORWARD, 0, 0.5, offset=0.25
    )
    assert len(waypoints) == 4
    np.testing.assert_allclose(waypoints[0], [1.25, 0.0, 1.0])


@pytest.mark.unit
@pytest.mark.parametrize(
    ("pos", "keeps_turnaround"),
    [
        ([1.2, 0.0, 1.0], True),  # Right behind the opening
        ([1.8, 0.0, 1.0], False),  # Far enough behind the gate
        ([1.2, 0.0, 1.6], False),  # Already above the frame
        ([0.8, 0.0, 1.6], False),  # Over the frame and back on the gate's front side
    ],
)
def test_gate_waypoints_keeps_turnaround_of_the_gate_just_passed(
    pos: list[float], keeps_turnaround: bool
):
    # Gate 1 lies behind gate 0, which the drone has just passed
    gates_pos = np.array([[1.0, 0.0, 1.0], [-1.0, 0.0, 1.0]])
    gates_normal = np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])
    waypoints, _ = gate_waypoints(
        np.array(pos), gates_pos, gates_normal, SEQUENCE, FORWARD, 1, 0.5, offset=0.25
    )
    turnaround = turnaround_waypoint(gates_pos[0], gates_normal[0], gates_pos[1], 0.5)
    assert len(waypoints) == 3 + keeps_turnaround
    if keeps_turnaround:
        np.testing.assert_allclose(waypoints[0], turnaround)
    np.testing.assert_allclose(waypoints[-3:, 0], [-0.75, -1.0, -1.25])


@pytest.mark.unit
def test_format_cli_input_layout():
    text = format_cli_input(
        np.zeros(3), np.array([1.0, 0, 0]), GATES_POS, np.array([0, 2.0, 0]), 9.81, 13.0, 10.0, 0.01
    )
    lines = text.splitlines()
    np.testing.assert_allclose(
        [float(x) for x in lines[0].split()], [9.81, 13, 10, 0.01, 1, 0, 0, 0, 2, 0]
    )
    assert lines[1] == "3"
    np.testing.assert_allclose([float(x) for x in lines[4].split()], GATES_POS[1])


@pytest.mark.unit
def test_parse_cli_output():
    samples = parse_cli_output("0 0 0 0 0 0 0\n0.5 1 2 3 4 5 6\n")
    np.testing.assert_allclose(samples[1], [0.5, 1, 2, 3, 4, 5, 6])


@pytest.mark.unit
@pytest.mark.parametrize("text", ["0 0 0 0 0 0 0\n", "0 1 2\n3 4 5\n"])
def test_parse_cli_output_rejects_malformed(text: str):
    with pytest.raises(ValueError):
        parse_cli_output(text)


@pytest.mark.unit
def test_run_pmm_missing_binary_raises(tmp_path: Path):
    with pytest.raises(RuntimeError, match="not found"):
        run_pmm("", cli_path=tmp_path / "missing")


@pytest.mark.unit
def test_reference_from_path_straight_line():
    points = np.zeros((50, 3))
    points[:, 0] = np.linspace(0.0, 2.0, 50) ** 2 / 2  # uneven spacing
    points = np.vstack((points[:1], points))  # repeated point
    reference = reference_from_path(points)
    assert reference.length == pytest.approx(2.0)
    np.testing.assert_allclose(reference(1.5), [1.5, 0.0, 0.0], atol=1e-9)
    np.testing.assert_allclose(reference(1.0, nu=1), [1.0, 0.0, 0.0], atol=1e-6)
    assert closest_progress(reference, np.array([0.7, 0.3, 0.0])) == pytest.approx(0.7)
    # Only the window around s_pred is searched, up to one of its 32 candidate spacings beyond
    progress = closest_progress(reference, np.array([1.9, 0, 0]), 0.5, (0.1, 0.2))
    assert 0.7 <= progress <= 0.7 + 0.3 / 31 + 1e-9


@pytest.mark.unit
def test_reference_from_path_follows_a_smoothed_circle():
    angle = np.linspace(0.0, np.pi, 400)
    points = np.stack((2 * np.cos(angle), 2 * np.sin(angle), np.ones_like(angle)), axis=1)
    reference = reference_from_path(smooth_path(points))
    s = np.linspace(0.0, reference.length, 100)
    radius = np.linalg.norm(reference(s)[:, :2], axis=1)
    # The smoothing pulls only the path's ends inwards
    np.testing.assert_allclose(radius[10:-10], 2.0, atol=5e-3)
    path = path_from_reference(reference)
    assert path.positions.shape == (N_PATH_POINTS, 3)
    assert float(path.length) == pytest.approx(reference.length, rel=1e-6)


@pytest.mark.unit
def test_reference_from_path_rejects_single_point():
    with pytest.raises(ValueError):
        reference_from_path(np.zeros((3, 3)))


@pytest.mark.integration
@pytest.mark.skipif(not PMM_CLI_PATH.is_file(), reason="pmm_cli is not built")
def test_run_pmm_passes_through_waypoints():
    waypoints = np.array([[1.0, 0.0, 1.0], [1.0, 1.0, 1.2], [0.0, 1.0, 1.0]])
    cli_input = format_cli_input(
        np.array([0.0, 0.0, 1.0]), np.zeros(3), waypoints, np.zeros(3), 9.81, 13.8
    )
    samples = run_pmm(cli_input)
    assert samples[-1, 0] > 0
    assert np.all(np.diff(samples[:, 0]) > 0)
    for waypoint in waypoints:
        assert np.min(np.linalg.norm(samples[:, 1:4] - waypoint, axis=1)) < 0.05


@pytest.mark.unit
def test_carry_progress_to_replanned_path():
    old_points = np.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]])
    old_path = path_from_reference(reference_from_path(old_points))
    # The new path starts where the drone is, 1.5 m along the old one
    new_reference = reference_from_path(np.array([[1.5, 0.0, 0.0], [5.0, 0.0, 0.0]]))
    assert carry_progress(old_path, 2.0, new_reference) == pytest.approx(0.5, abs=1e-3)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("next_center", "next_direction", "turns"),
    [
        ([2.0, 0.0, 0.0], [1.0, 0.0, 0.0], False),  # Straight ahead
        ([-1.0, 1.0, 0.0], [0.0, 1.0, 0.0], True),  # Behind the gate
        # Stacked below, passed backwards: approached from behind the gate's plane, which the path
        # reaches without coming back through it, even with the center slightly behind the plane
        ([-0.05, 0.0, -0.7], [-1.0, 0.0, 0.0], False),
    ],
)
def test_needs_turnaround(next_center: list[float], next_direction: list[float], turns: bool):
    center, direction = np.zeros(3), np.array([1.0, 0.0, 0.0])
    assert needs_turnaround(center, direction, np.array(next_center), np.array(next_direction)) == (
        turns
    )


@pytest.mark.unit
def test_smooth_path_rounds_corners_but_keeps_start_and_straight_parts():
    corner = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0]])
    smoothed = smooth_path(corner, sigma=0.1, ds=0.01)
    np.testing.assert_allclose(smoothed[0], corner[0])
    # The corner is cut by a few centimeters, the straight parts away from it are not moved
    assert 0.01 < np.min(np.linalg.norm(smoothed - corner[1], axis=1)) < 0.1
    straight = smoothed[(smoothed[:, 0] > 0.2) & (smoothed[:, 0] < 0.6)]
    np.testing.assert_allclose(straight[:, 1], 0.0, atol=1e-6)


@pytest.mark.integration
@pytest.mark.skipif(not PMM_CLI_PATH.is_file(), reason="pmm_cli is not built")
def test_pmm_planner_replans_when_a_gate_is_passed():
    config = load_config(REAL_TRACK)
    gates_pos = np.array([[2.0, 0.0, 0.67], [2.0, 0.0, 1.4], [-1.0, 1.0, 0.67], [-1.0, -1.0, 1.2]])
    yaws = np.array([0.0, 0.0, 0.8, 2.35])
    gates_quat = np.stack([[0.0, 0.0, np.sin(y / 2), np.cos(y / 2)] for y in yaws])
    obs = {
        "pos": np.array([0.5, -1.0, 0.1]),
        "vel": np.zeros(3),
        "gates_pos": gates_pos,
        "gates_quat": gates_quat,
        "gates_visited": np.zeros(4, dtype=bool),
        "obstacles_pos": np.array([[5.0, 5.0, 1.5]]),
        "obstacles_visited": np.zeros(1, dtype=bool),
        "gate_sequence": np.array([2, 1, 0]),
        "gate_sequence_direction": np.array([1, 1, -1]),
        "n_gates_passed": 0,
    }
    planner = PMMPlanner(obs, config)
    first, _ = planner.plan(obs)
    assert planner.plan(obs) == (first, False)  # Nothing changed
    obs = obs | {"pos": np.array([-0.8, 1.2, 0.7]), "vel": np.array([1.0, 1.0, 0.0])}
    obs["n_gates_passed"] = 1
    replanned, changed = planner.plan(obs)
    assert changed
    assert replanned is not first
    np.testing.assert_allclose(replanned(0.0), obs["pos"], atol=1e-6)


@pytest.mark.unit
@pytest.mark.parametrize(("x", "keeps_exit"), [(1.05, True), (1.2, False), (0.9, False)])
def test_gate_waypoints_keeps_after_waypoint_of_the_gate_just_passed(x: float, keeps_exit: bool):
    # The drone passed gate 0 (facing +x at x = 1) and heads to gate 1 stacked below it, passed
    # backwards. The exit waypoint stays until the drone is within CENTER_SKIP of it.
    gates_pos = np.array([[1.0, 0.0, 1.4], [1.0, 0.0, 0.67]])
    gates_normal = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    direction = np.array([1, -1])
    waypoints, _ = gate_waypoints(
        np.array([x, 0.0, 1.4]), gates_pos, gates_normal, SEQUENCE, direction, 1, 0.5, offset=0.25
    )
    assert len(waypoints) == 3 + keeps_exit
    if keeps_exit:
        np.testing.assert_allclose(waypoints[0], [1.25, 0.0, 1.4])
    np.testing.assert_allclose(
        waypoints[-3:], [[1.25, 0.0, 0.67], [1.0, 0.0, 0.67], [0.75, 0.0, 0.67]]
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    ("x", "n_passed", "clear"), [(1.1, 1, False), (1.3, 1, True), (0.0, 0, True)]
)
def test_clear_of_passed_gate(x: float, n_passed: int, clear: bool):
    pos = np.array([x, 0.0, 1.0])
    assert clear_of_passed_gate(pos, GATES_POS, GATES_NORMAL, SEQUENCE, FORWARD, n_passed) == clear


@pytest.mark.integration
@pytest.mark.skipif(not PMM_CLI_PATH.is_file(), reason="pmm_cli is not built")
def test_pmm_planner_keeps_the_previous_path_when_a_replan_fails(monkeypatch: pytest.MonkeyPatch):
    config = load_config(REAL_TRACK)
    obs = {
        "pos": np.array([0.0, 0.0, 1.0]),
        "vel": np.zeros(3),
        "gates_pos": GATES_POS,
        "gates_quat": np.array(
            [[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, np.sin(np.pi / 4), np.cos(np.pi / 4)]]
        ),
        "gates_visited": np.zeros(2, dtype=bool),
        "obstacles_pos": np.array([[5.0, 5.0, 1.5]]),
        "obstacles_visited": np.zeros(1, dtype=bool),
        "gate_sequence": SEQUENCE,
        "gate_sequence_direction": FORWARD,
        "n_gates_passed": 0,
    }
    planner = PMMPlanner(obs, config)
    first, _ = planner.plan(obs)

    def infeasible(cli_input: str) -> None:
        raise RuntimeError("PMM planner failed: no feasible trajectory")

    monkeypatch.setattr("lsy_drone_racing.control.planner.pmm.run_pmm", infeasible)
    obs = obs | {"gates_visited": np.array([True, False])}
    assert planner.plan(obs) == (first, False)
