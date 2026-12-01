import numpy as np
import pytest

pmm = pytest.importorskip(
    "lsy_drone_racing.control.planner.pmm", reason="the PMM extension is not built"
)

G = 9.81
MAX_ACC = 24.0  # thrust acceleration limit, |a - g|
MAX_VEL = 11.0
WAYPOINTS = np.array(
    [[0.5, -1.0, 0.1], [-1.0, 1.0, 0.67], [2.0, 0.0, 1.4], [2.0, 0.0, 0.67], [-1.0, -1.0, 1.2]]
)


def plan(**kwargs: object) -> pmm.PMMTrajectory:
    args = dict(
        waypoints=WAYPOINTS,
        start_vel=np.zeros(3),
        end_vel=[2.0, 0.0, 0.0],
        max_acc_norm=MAX_ACC,
        max_vel_norm=MAX_VEL,
        gravity=G,
    )
    return pmm.plan_pmm(**{**args, **kwargs})


@pytest.mark.unit
def test_straight_line_matches_bang_bang():
    # Horizontal, from rest to rest: full thrust tilted to hold the height leaves sqrt(T^2 - g^2)
    distance = 3.0
    trajectory = plan(
        waypoints=[[0.0, 0.0, 1.0], [distance, 0.0, 1.0]],
        start_vel=np.zeros(3),
        end_vel=np.zeros(3),
    )
    acc = np.sqrt(MAX_ACC**2 - G**2)
    assert trajectory.duration == pytest.approx(2 * np.sqrt(distance / acc), rel=1e-3)


@pytest.mark.unit
def test_sampled_trajectory_connects_the_waypoints_within_the_limits():
    trajectory = plan()
    samples = trajectory.sample(0.005)
    assert samples.pos.shape == samples.vel.shape == samples.acc.shape == (len(samples.t), 3)
    np.testing.assert_allclose(samples.pos[0], WAYPOINTS[0], atol=1e-9)
    # Every waypoint is passed: some sample lies within one period's travel of it
    for waypoint in WAYPOINTS:
        assert np.min(np.linalg.norm(samples.pos - waypoint, axis=1)) < 0.005 * MAX_VEL
    thrust = np.linalg.norm(samples.acc - np.array([0.0, 0.0, -G]), axis=1)
    assert thrust.max() <= MAX_ACC + 0.05  # the thrust decomposition stops this close to the limit
    assert np.linalg.norm(samples.vel, axis=1).max() <= MAX_VEL + 1e-6
    assert samples.t[-1] <= trajectory.duration + 1e-9


@pytest.mark.unit
def test_waypoint_velocities_keep_the_given_boundary_velocities():
    velocities = plan().waypoint_velocities()
    assert velocities.shape == WAYPOINTS.shape
    np.testing.assert_allclose(velocities[0], np.zeros(3), atol=1e-9)
    np.testing.assert_allclose(velocities[-1], [2.0, 0.0, 0.0], atol=1e-9)
    np.testing.assert_allclose(plan().waypoint_positions(), WAYPOINTS)


@pytest.mark.unit
def test_gravity_is_set_per_call():
    # The planner keeps gravity as global state: a call with other gravity must not leak into the
    # next one
    reference = plan().duration
    plan(gravity=3.0)
    assert plan().duration == pytest.approx(reference)


@pytest.mark.unit
def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        plan(waypoints=[[0.0, 0.0, 0.0]])
    with pytest.raises(ValueError):
        plan(start_vel=[0.0, 0.0])
    with pytest.raises(RuntimeError):
        plan(max_acc_norm=5.0)  # the thrust cannot even hold the drone against gravity
