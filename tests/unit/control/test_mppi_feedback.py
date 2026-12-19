"""Tests of the feedback sampling of the MPPI controller (`mppi/feedback.py`)."""

import dataclasses

import jax.numpy as jnp
import numpy as np
import pytest
from crazyflow.dynamics import Dynamics, load_params

from lsy_drone_racing.control.mppi.config import load_mppi_config
from lsy_drone_racing.control.mppi.cost import path_geometry
from lsy_drone_racing.control.mppi.dynamics import (
    action_limits,
    build_grids,
    hover_thrust,
    resample_actions,
    rollout,
    select_grid,
)
from lsy_drone_racing.control.mppi.feedback import (
    SubSteps,
    TrackingPath,
    at_checks,
    check_map,
    feedback_rollout,
    feedback_samples,
    first_action,
    target_speeds,
    tracking_action,
)

DT = 0.02


@pytest.fixture(scope="module")
def params() -> dict:
    return load_params(Dynamics.so_rpy_rotor_drag, "cf21B_500")


@pytest.fixture(scope="module")
def cfg():  # noqa: ANN201
    return load_mppi_config(overrides={"sampling": "feedback"})


def _straight_path(n: int = 300, ds: float = 0.05, z: float = 1.0) -> TrackingPath:
    s = np.arange(n) * ds - 0.5
    window = np.column_stack([s, np.zeros(n), np.full(n, z), s]).astype(np.float32)
    geom = path_geometry(jnp.asarray(window))
    return geom


def _sub_steps(params: dict, n_sub: tuple[int, ...], dts: np.ndarray) -> SubSteps:
    sub_dts = np.repeat(dts / np.asarray(n_sub), n_sub)
    grid = select_grid(build_grids(params, sub_dts[None]), 0)
    first = np.concatenate([[True] + [False] * (n - 1) for n in n_sub])
    return SubSteps(
        step=jnp.asarray(np.repeat(np.arange(len(n_sub)), n_sub)),
        first=jnp.asarray(first),
        dts=grid.dts,
        disc=grid.disc,
    )


def _hover_state(z: float = 1.0) -> jnp.ndarray:
    return jnp.zeros(13).at[2].set(z)


@pytest.mark.unit
def test_feedback_is_the_default():
    assert load_mppi_config().sampling == "feedback"


@pytest.mark.unit
def test_resample_fills_zeros_past_the_end():
    U = jnp.ones((5, 4))
    dts = jnp.full(5, DT)
    out = resample_actions(U, dts, dts, DT, hold_last=False)
    np.testing.assert_allclose(out[:4], 1.0, rtol=1e-5)
    np.testing.assert_allclose(out[4], 0.0, atol=1e-5)
    np.testing.assert_allclose(resample_actions(U, dts, dts, DT)[4], 1.0, rtol=1e-5)


@pytest.mark.unit
def test_tracking_action_hovers_on_the_reference(params: dict, cfg):  # noqa: ANN001
    x = _hover_state()
    u = tracking_action(
        x, x[:3], jnp.zeros(3), jnp.array([1.0, 0, 0]), cfg.feedback, params, jnp.zeros(3)
    )
    np.testing.assert_allclose(u[:3], 0.0, atol=1e-6)
    np.testing.assert_allclose(u[3], hover_thrust(params), rtol=1e-5)


@pytest.mark.unit
def test_target_speeds_are_limited(cfg):  # noqa: ANN001
    geom = _straight_path()
    v = np.asarray(target_speeds(geom, cfg.feedback))
    assert np.all(v <= cfg.feedback.v_max + 1e-6)
    # a straight path has no curve to slow down for
    np.testing.assert_allclose(v, cfg.feedback.v_max, rtol=1e-5)


def _rollout(params: dict, cfg, D: jnp.ndarray, m: float, sub: SubSteps):  # noqa: ANN001, ANN202
    lo, hi = action_limits(params)
    geom = _straight_path()
    return feedback_rollout(
        _hover_state(),
        (D, jnp.asarray(m)),
        path=TrackingPath(geom, target_speeds(geom, cfg.feedback)),
        sub=sub,
        lo=lo,
        hi=hi,
        params=params,
        fc=cfg.feedback,
        dist_acc=jnp.zeros(3),
        max_speed=cfg.planner.progress_max_speed,
        progress_behind=cfg.planner.progress_behind,
        path_reach=(2, 8),
        n_lookahead=6,
    )


@pytest.mark.unit
def test_tracking_controller_follows_a_straight_path(params: dict, cfg):  # noqa: ANN001
    n_sub = (1,) * 10 + (5,) * 10
    dts = np.array([DT] * 10 + [0.1] * 10, dtype=np.float32)
    sub = _sub_steps(params, n_sub, dts)
    r = _rollout(params, cfg, jnp.zeros((20, 4)), 1.0, sub)
    assert r.X.shape == (sum(n_sub) + 1, 13)
    assert r.U.shape == r.offsets.shape == (20, 4)
    # it flies forwards along the path and stays close to it
    assert float(r.s[-1]) > 1.0
    assert np.all(np.diff(np.asarray(r.s)) >= -1e-6)
    # (it sinks by about 0.1 m while it tilts to accelerate from hover to full speed)
    assert float(np.max(np.asarray(r.dist_sq))) < 0.15**2
    # zero offsets apply the controller's action unchanged, where it is within the limits
    lo, hi = (np.asarray(a) for a in action_limits(params))
    inside = (np.asarray(r.U) > lo + 1e-6) & (np.asarray(r.U) < hi - 1e-6)
    assert inside.mean() > 0.5
    np.testing.assert_allclose(np.asarray(r.offsets)[inside], 0.0, atol=1e-5)


@pytest.mark.unit
def test_open_loop_sample_matches_plain_rollout(params: dict, cfg):  # noqa: ANN001
    n_sub = (1,) * 4 + (3,) * 2
    dts = np.array([DT] * 4 + [0.12] * 2, dtype=np.float32)
    sub = _sub_steps(params, n_sub, dts)
    D = jnp.tile(jnp.array([0.1, -0.05, 0.0, hover_thrust(params)]), (6, 1))
    r = _rollout(params, cfg, D, 0.0, sub)
    U_sub = D[np.repeat(np.arange(6), n_sub)]
    X = rollout(_hover_state(), U_sub, params, sub.dts, sub.disc)
    np.testing.assert_allclose(r.X, X, atol=1e-5)
    np.testing.assert_allclose(r.U, D, atol=1e-6)


@pytest.mark.unit
def test_feedback_samples_anchor_samples():
    U_nom = jnp.full((6, 4), 0.1)
    U_hover = jnp.tile(jnp.array([0.0, 0.0, 0.0, 0.4]), (6, 1))
    D, m = feedback_samples(
        jnp.zeros(2, dtype=jnp.uint32),
        U_nom,
        sigma=jnp.ones((6, 4)),
        n_samples=16,
        U_hover=U_hover,
        n_near=2,
        near_fraction=0.0,
    )
    assert D.shape == (16, 6, 4) and m.shape == (16,)
    np.testing.assert_allclose(D[0], U_nom)
    np.testing.assert_allclose(D[1], 0.0)
    np.testing.assert_allclose(D[2], U_hover)
    np.testing.assert_allclose(m, np.r_[1, 1, 0, np.ones(13)])


@pytest.mark.unit
def test_check_map_places_checks_among_sub_steps():
    # one grid step of 4 checks over 2 sub-steps, one of 3 checks over 1, one of 1 over 1
    cm = check_map((2, 1, 1), (4, 3, 1))
    np.testing.assert_array_equal(cm.sub, [0, 0, 1, 1, 2, 2, 2, 3])
    np.testing.assert_allclose(cm.frac, [0.5, 1, 0.5, 1, 1 / 3, 2 / 3, 1, 1], rtol=1e-6)
    # equal counts: every check is the end of its sub-step
    cm = check_map((1, 3), (1, 3))
    np.testing.assert_array_equal(cm.sub, [0, 1, 2, 3])
    np.testing.assert_allclose(cm.frac, 1.0)


@pytest.mark.unit
def test_coarse_sub_steps_match_fine_ones_at_the_checks(params: dict, cfg):  # noqa: ANN001
    """Rollouts in sub-steps twice as long, interpolated at the checks, stay close to fine ones."""
    dts = np.array([DT] * 4 + [0.16] * 4, dtype=np.float32)
    n_checks = (1,) * 4 + (4,) * 4
    n_coarse = (1,) * 4 + (2,) * 4
    D = jnp.zeros((8, 4))
    fine = _rollout(params, cfg, D, 1.0, _sub_steps(params, n_checks, dts))
    sub = _sub_steps(params, n_coarse, dts)
    coarse = _rollout(params, cfg, D, 1.0, sub)
    pos, s, dist_sq = at_checks(
        coarse, sub.dts, check_map(n_coarse, n_checks), jnp.asarray(0.0), jnp.asarray(0.0)
    )
    assert pos.shape == fine.X[:, :3].shape and s.shape == fine.s.shape
    # the tracking controller runs half as often, so the paths differ by a few centimeters
    np.testing.assert_allclose(pos, fine.X[:, :3], atol=0.05)
    np.testing.assert_allclose(s, fine.s, atol=0.06)
    # at the ends of the coarse sub-steps, the interpolation returns the simulated states
    ends = np.flatnonzero(np.asarray(check_map(n_coarse, n_checks).frac) == 1.0)
    np.testing.assert_allclose(pos[1:][ends], coarse.X[1:, :3], atol=1e-6)


@pytest.mark.unit
def test_first_action_is_the_rollouts_first_action(params: dict, cfg):  # noqa: ANN001
    n_sub = (1,) * 4 + (3,) * 2
    dts = np.array([DT] * 4 + [0.12] * 2, dtype=np.float32)
    D = jnp.tile(jnp.array([0.05, -0.02, 0.0, 0.01]), (6, 1))
    r = _rollout(params, cfg, D, 1.0, _sub_steps(params, n_sub, dts))
    lo, hi = action_limits(params)
    geom = _straight_path()
    u0 = first_action(
        _hover_state(),
        D[0],
        path=TrackingPath(geom, target_speeds(geom, cfg.feedback)),
        lo=lo,
        hi=hi,
        params=params,
        fc=cfg.feedback,
        dist_acc=jnp.zeros(3),
        n_lookahead=6,
    )
    np.testing.assert_allclose(u0, r.U[0], atol=1e-6)


@pytest.mark.unit
def test_target_speeds_ramp_up_from_the_current_speed(cfg):  # noqa: ANN001
    geom = _straight_path()
    fc = dataclasses.replace(cfg.feedback, a_accel=4.0)
    v = np.asarray(target_speeds(geom, fc, jnp.asarray(0.5)))
    d = np.maximum(np.asarray(geom.offsets) - float(geom.offsets[geom.start]), 0.0)
    np.testing.assert_allclose(v, np.minimum(fc.v_max, np.sqrt(0.25 + 8.0 * d)), rtol=1e-5)
    assert v[int(geom.start)] == pytest.approx(0.5)


@pytest.mark.unit
def test_gate_margin_widens_the_frame():
    from lsy_drone_racing.control.mppi.cost import CostGeometry, gate_frame_cost
    from lsy_drone_racing.control.utils.utils import GateGeometry

    cg = CostGeometry(0.05, GateGeometry(inner=0.2, outer=0.3, half_depth=0.02), 0.1)
    gate = jnp.array([[0.0, 0.0, 1.0, 1.0, 0.0, 0.0]])
    # in the opening, 0.13 m from the center: free with the drone's radius only (0.2 - 0.05)
    pos = jnp.array([[0.0, 0.13, 1.0]])
    w = jnp.ones(1)
    assert float(gate_frame_cost(pos, gate, cg, w)) == 0.0
    assert float(gate_frame_cost(pos, jnp.hstack((gate, jnp.zeros((1, 1)))), cg, w)) == 0.0
    assert float(gate_frame_cost(pos, jnp.hstack((gate, jnp.full((1, 1), 0.05))), cg, w)) > 0.0


@pytest.mark.unit
@pytest.mark.parametrize(
    ("unrevealed", "always", "expected"),
    [(0.05, 0.04, [0.04, 0.05]), (0.03, 0.04, [0.04, 0.04]), (0.0, 0.0, None)],
)
def test_gate_margin_of_revealed_and_unrevealed_gates(
    unrevealed: float, always: float, expected: list[float] | None
):
    from types import SimpleNamespace

    from lsy_drone_racing.control.attitude_mppi import AttitudeMPPI

    costs = SimpleNamespace(gate_margin=unrevealed, gate_margin_always=always)
    controller = SimpleNamespace(_cfg=SimpleNamespace(costs=costs))
    obs = {
        "gates_pos": np.zeros((2, 3)),
        "gates_quat": np.tile([0.0, 0.0, 0.0, 1.0], (2, 1)),
        "gates_visited": np.array([True, False]),
    }
    gates = np.asarray(AttitudeMPPI._get_gates_pos_and_normal(controller, obs))
    if expected is None:
        assert gates.shape == (2, 6)
    else:
        np.testing.assert_allclose(gates[:, 6], expected, rtol=1e-6)
