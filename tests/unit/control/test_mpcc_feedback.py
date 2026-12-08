"""Tests of MPCC++ with feedback sampling (`mpcc/feedback_mpcc.py`)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from crazyflow.dynamics import Dynamics, load_params

from lsy_drone_racing.control.attitude_mppi_mpcc_pp_feedback import PARAMS_FILE
from lsy_drone_racing.control.mpcc.config import FeedbackMPCCPPParams, weights_dict
from lsy_drone_racing.control.mpcc.config import load_params as load_controller_params
from lsy_drone_racing.control.mpcc.cost import ProgressLimits
from lsy_drone_racing.control.mpcc.cost_pp import mpcc_pp_cost
from lsy_drone_racing.control.mpcc.feedback_mpcc import (
    feedback_mpcc_update,
    prepare_grids,
    progress_feedback_rollout,
    progress_on_sub_steps,
    time_weights,
    timed_gate_pass_reward,
    weighted_pp_cost,
)
from lsy_drone_racing.control.mpcc.mppi_mpcc import gate_pass_reward, progress_rollout
from lsy_drone_racing.control.mpcc.path import ArcLengthPath
from lsy_drone_racing.control.mppi.dynamics import (
    action_limits,
    discretize,
    hover_thrust,
    rollout,
    select_grid,
)
from lsy_drone_racing.control.mppi.feedback import SubSteps

DT = 0.02
NO_LIMITS = ProgressLimits(v_max=jnp.inf, dv_max=jnp.inf, v_slow=jnp.inf, slack=1.0)
FAR_GATE = jnp.array([[100.0, 100.0, 1.0, 1.0, 0.0, 0.0]])


@pytest.fixture(scope="module")
def model() -> dict:
    return load_params(Dynamics.so_rpy_rotor_drag, "cf21B_500")


@pytest.fixture(scope="module")
def params() -> FeedbackMPCCPPParams:
    return load_controller_params(FeedbackMPCCPPParams, PARAMS_FILE)


def straight_path(length: float = 20.0, n_points: int = 2001) -> ArcLengthPath:
    """Path along the x-axis at 1 m height."""
    positions = np.zeros((n_points, 3))
    positions[:, 0] = np.linspace(0.0, length, n_points)
    positions[:, 2] = 1.0
    tangents = np.tile([1.0, 0.0, 0.0], (n_points, 1))
    return ArcLengthPath(jnp.asarray(length), jnp.asarray(positions), jnp.asarray(tangents))


def sub_steps(params: FeedbackMPCCPPParams, model: dict, grid_index: int) -> SubSteps:
    grids = prepare_grids(model, params.grid, params.horizon, DT)
    sub_grid = select_grid(grids.sub_grids, grid_index)
    return SubSteps(step=grids.step, first=grids.first, dts=sub_grid.dts, disc=sub_grid.disc)


def uniform_sub_steps(model: dict, horizon: int) -> SubSteps:
    """One sub-step per grid step of one control period."""
    return SubSteps(
        step=jnp.arange(horizon),
        first=jnp.ones(horizon, dtype=bool),
        dts=jnp.full(horizon, DT, dtype=jnp.float32),
        disc=discretize(model, np.full(horizon, DT)),
    )


@pytest.mark.unit
def test_prepare_grids_divides_every_grid_into_short_sub_steps(params, model):  # noqa: ANN001
    grids = prepare_grids(model, params.grid, params.horizon, DT)
    assert np.all(np.diff(grids.lengths) > 0)
    np.testing.assert_allclose(grids.lengths[[0, -1]], [1.0, 3.0], rtol=1e-4)
    for g in range(len(grids.lengths)):
        grid = select_grid(grids.grids, g)
        sub = select_grid(grids.sub_grids, g)
        assert np.all(np.asarray(sub.dts) <= params.grid.substep + 1e-6)
        step_sums = jax.ops.segment_sum(sub.dts, grids.step, num_segments=params.horizon)
        np.testing.assert_allclose(step_sums, grid.dts, rtol=1e-5)
    # The first grid step is the next control step, as a single sub-step
    assert bool(grids.first[1])
    np.testing.assert_allclose(select_grid(grids.sub_grids, 0).dts[0], DT)


@pytest.mark.unit
def test_prepare_grids_rejects_a_first_step_longer_than_the_control_period(params, model):  # noqa: ANN001
    with pytest.raises(ValueError, match="control period"):
        # Longer than one sub-step of at most 0.04 s
        prepare_grids(model, params.grid, params.horizon, 4 * DT)


@pytest.mark.unit
def test_progress_on_uniform_sub_steps_matches_progress_rollout(model):  # noqa: ANN001
    path = straight_path()
    dv = jnp.linspace(-2.0, 5.0, 30)
    speed_limit = jnp.full(len(path.positions), 3.0)
    args = (path, speed_limit, FAR_GATE, jnp.zeros(1, dtype=bool))
    theta, v_theta, dv_eff = progress_on_sub_steps(
        jnp.float32(1.0), jnp.float32(0.5), dv, uniform_sub_steps(model, 30), *args, NO_LIMITS
    )
    theta_ref, v_ref, dv_ref = progress_rollout(
        jnp.float32(1.0), jnp.float32(0.5), dv, *args, DT, NO_LIMITS
    )
    np.testing.assert_allclose(theta, theta_ref, rtol=1e-6)
    np.testing.assert_allclose(v_theta, v_ref, rtol=1e-6)
    np.testing.assert_allclose(dv_eff, dv_ref, rtol=1e-4, atol=1e-4)


@pytest.mark.unit
def test_progress_acceleration_holds_over_a_grid_step(params, model):  # noqa: ANN001
    sub = sub_steps(params, model, grid_index=-1)
    dv = jnp.full(params.horizon, 1.0)
    path = straight_path(100.0)
    speed_limit = jnp.full(len(path.positions), 100.0)
    theta, v_theta, dv_eff = progress_on_sub_steps(
        jnp.float32(0.0), jnp.float32(0.0), dv, sub, path, speed_limit,
        FAR_GATE, jnp.zeros(1, dtype=bool), NO_LIMITS,
    )  # fmt: skip
    t = jnp.concatenate((jnp.zeros(1), jnp.cumsum(sub.dts)))
    np.testing.assert_allclose(v_theta, t, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(dv_eff, 1.0, rtol=1e-4)
    assert np.all(np.diff(theta) >= 0)


@pytest.mark.unit
def test_time_weights_are_one_on_undiscounted_control_periods():
    state_w, input_w = time_weights(jnp.full(5, DT), DT, jnp.inf)
    np.testing.assert_allclose(state_w, np.ones(6))
    np.testing.assert_allclose(input_w, np.ones(5))
    state_w, input_w = time_weights(jnp.array([DT, 2 * DT]), DT, 0.1)
    np.testing.assert_allclose(state_w, [1.0, np.exp(-0.2), 2 * np.exp(-0.6)], rtol=1e-5)
    np.testing.assert_allclose(input_w, [1.0, 2 * np.exp(-0.2)], rtol=1e-5)


@pytest.mark.unit
def test_weighted_cost_with_unit_weights_is_the_mpcc_pp_cost(params):  # noqa: ANN001
    path = straight_path()
    rng = np.random.default_rng(0)
    X = jnp.asarray(rng.normal(size=(11, 13)), dtype=jnp.float32)
    X = X.at[:, 0].set(jnp.linspace(0.0, 1.0, 11))
    U = jnp.asarray(rng.normal(size=(10, 4)), dtype=jnp.float32)
    theta = jnp.linspace(0.0, 1.1, 11)
    v_theta = jnp.linspace(0.5, 1.5, 11)
    inputs = {
        "weights": weights_dict(params.weights),
        "half_width": jnp.full(len(path.positions), 0.4),
        "gates_pos": FAR_GATE[:, :3],
        "gates_revealed": jnp.zeros(1, dtype=bool),
        "slow_radius": 1.0,
    }
    u_prev = jnp.zeros(4)
    expected = mpcc_pp_cost(X, U, u_prev, theta, v_theta, jnp.zeros(10), path, inputs)
    cost = weighted_pp_cost(X, U, u_prev, theta, v_theta, path, inputs, jnp.ones(11), jnp.ones(10))
    np.testing.assert_allclose(cost, expected, rtol=1e-5)


@pytest.mark.unit
def test_timed_gate_pass_reward_on_a_uniform_grid_is_the_gate_pass_reward():
    gate = jnp.array([[0.5, 0.0, 1.0, 1.0, 0.0, 0.0]])
    pos = jnp.column_stack((jnp.linspace(0.0, 1.0, 11), jnp.zeros(11), jnp.ones(11)))
    active = jnp.ones(1, dtype=bool)
    t = jnp.arange(11) * DT
    np.testing.assert_allclose(
        timed_gate_pass_reward(pos, gate, active, 3.0, t),
        gate_pass_reward(pos, gate, active, 3.0),
        rtol=1e-6,
    )


def rollout_args(params: FeedbackMPCCPPParams, model: dict, sub: SubSteps) -> dict:
    lo, hi = action_limits(model)
    path = straight_path()
    return {
        "theta0": jnp.float32(0.0),
        "v_theta0": jnp.float32(0.0),
        "sub": sub,
        "path": path,
        "speed_limit": jnp.full(len(path.positions), 100.0),
        "gates": FAR_GATE,
        "gates_revealed": jnp.zeros(1, dtype=bool),
        "limits": NO_LIMITS,
        "lo": lo,
        "hi": hi,
        "params": model,
        "tracking": params.tracking,
    }


def hover_state(model: dict, pos: list[float]) -> jnp.ndarray:
    x = jnp.zeros(13).at[:3].set(jnp.asarray(pos))
    return x.at[12].set(hover_thrust(model))


@pytest.mark.unit
def test_open_loop_sample_matches_plain_rollout(params, model):  # noqa: ANN001
    sub = uniform_sub_steps(model, params.horizon)
    rng = np.random.default_rng(1)
    U = jnp.asarray(rng.normal(scale=0.1, size=(params.horizon, 4)), dtype=jnp.float32)
    U = U.at[:, 3].add(hover_thrust(model))
    x0 = hover_state(model, [0.0, 0.0, 1.0])
    sample = (U, jnp.float32(0.0), jnp.zeros(params.horizon))
    r = progress_feedback_rollout(x0, sample, **rollout_args(params, model, sub))
    expected = rollout(x0, U, model, sub.dts, sub.disc)
    np.testing.assert_allclose(r.X, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.unit
def test_feedback_rollout_follows_the_progress_along_a_straight_path(params, model):  # noqa: ANN001
    sub = sub_steps(params, model, grid_index=-1)
    x0 = hover_state(model, [0.0, 0.1, 0.9])  # 0.1 m beside and below the path
    # The progress accelerates to 2 m/s in the first second and keeps that speed
    grid_dts = select_grid(prepare_grids(model, params.grid, params.horizon, DT).grids, -1).dts
    t_start = jnp.concatenate((jnp.zeros(1), jnp.cumsum(grid_dts)[:-1]))
    dv = jnp.where(t_start < 1.0, 2.0, 0.0)
    sample = (jnp.zeros((params.horizon, 4)), jnp.float32(1.0), dv)
    r = progress_feedback_rollout(x0, sample, **rollout_args(params, model, sub))
    pos = np.asarray(r.X[:, :3])
    # Back on the path after a while, and keeping up with the progress
    late = np.asarray(r.theta) > 3.0
    assert np.all(np.abs(pos[late, 1]) < 0.05)
    assert np.all(np.abs(pos[late, 2] - 1.0) < 0.05)
    assert np.all(np.abs(pos[late, 0] - np.asarray(r.theta)[late]) < 0.25)
    # Without clipping, the applied offsets are the sampled ones
    np.testing.assert_allclose(r.offsets, 0.0, atol=1e-5)


@pytest.mark.unit
def test_update_returns_a_finite_plan_and_action(params, model):  # noqa: ANN001
    grids = prepare_grids(model, params.grid, params.horizon, DT)
    path = straight_path()
    lo, hi = action_limits(model)
    hover = jnp.array([0.0, 0.0, 0.0, hover_thrust(model)])
    update = jax.jit(
        lambda *args: feedback_mpcc_update(
            *args,
            grids=grids,
            limits=NO_LIMITS,
            params=model,
            tracking=params.tracking,
            lo=lo,
            hi=hi,
            U_hover=jnp.tile(hover, (params.horizon, 1)),
            n_samples=64,
            sigma=params.sampling.sigma,
            sigma_dt_exponent=params.sigma_dt_exponent,
            sigma_dv_theta=params.sampling.sigma_dv_theta,
            delta_decay=params.delta_decay,
            target_ess=0.1,
            discount_tau=params.discount_tau,
            dt=DT,
            drone_radius=jnp.float32(0.086),
            gate_margin=jnp.float32(0.02),
            obstacle_radius=jnp.float32(0.015),
            collision_weights={
                "w_obs": 1.0,
                "obstacle_sigma": 0.1,
                "w_crash": 100.0,
                "w_gate_pass": 10.0,
            },
        )
    )
    result = update(
        jax.random.key(0),
        hover_state(model, [0.0, 0.0, 1.0]),
        jnp.float32(0.0),
        jnp.float32(0.0),
        jnp.zeros((params.horizon, 4)),
        jnp.zeros(params.horizon),
        hover,
        3,
        len(grids.lengths) - 1,
        path,
        jnp.full(len(path.positions), 100.0),
        FAR_GATE,
        jnp.zeros(1, dtype=bool),
        FAR_GATE,
        jnp.ones(1, dtype=bool),
        jnp.array([[50.0, 50.0, 1.0]]),
        jnp.zeros(1),
        jnp.array([[-3.0, -3.0, 0.0], [30.0, 3.0, 2.5]]),
        {
            "weights": weights_dict(params.weights),
            "half_width": jnp.full(len(path.positions), 0.4),
            "gates_pos": FAR_GATE[:, :3],
            "gates_revealed": jnp.zeros(1, dtype=bool),
            "slow_radius": 1.0,
        },
    )
    n_states = len(select_grid(grids.sub_grids, 3).dts) + 1
    assert result.D.shape == (params.horizon, 4)
    assert result.dv_theta.shape == (params.horizon,)
    assert result.theta.shape == result.v_theta.shape == (n_states,)
    assert result.mean_path.shape == (n_states, 3)
    assert np.all(np.isfinite(result.action))
    assert np.all(np.asarray(result.action) >= np.asarray(lo) - 1e-6)
    assert np.all(np.asarray(result.action) <= np.asarray(hi) + 1e-6)
    # The progress moves forward along the path, and so does the plan's drone
    assert float(result.theta[-1]) > 0.0
