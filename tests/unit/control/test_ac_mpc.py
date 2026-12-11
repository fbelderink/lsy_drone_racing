from __future__ import annotations

from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from crazyflow.dynamics import Dynamics, load_params
from crazyflow.dynamics.so_rpy.dynamics import dynamics_euler
from crazyflow.dynamics.utils.rotation import ang_vel2rpy_rates
from scipy.spatial.transform import Rotation as R

from lsy_drone_racing.control.ac_mpc.env import (
    START_DISTANCE,
    START_OFFSET,
    START_SPEED,
    hover_rotor_speed,
    outside_limits,
    start_before_gate,
)
from lsy_drone_racing.control.ac_mpc.evaluation import ranking_key
from lsy_drone_racing.control.ac_mpc.ilqr import linearize, nominal_inputs, rollout, solve
from lsy_drone_racing.control.ac_mpc.model import (
    body_z_axis,
    cap_thrust,
    denormalize_action,
    hover_thrust,
    load_model_params,
    normalize_action,
    state_derivative,
)
from lsy_drone_racing.control.ac_mpc.networks import (
    TAU_DIM,
    THRUST_INDEX,
    build_actor,
    cost_from_outputs,
)
from lsy_drone_racing.control.ac_mpc.observation import (
    N_OBS,
    N_OBSTACLES,
    gate_corners,
    matrix_to_rpy,
    mpc_state,
    obstacle_features,
    pass_frame,
    policy_observation,
    quat_to_matrix,
    rpy_rates,
    target_gates,
)
from lsy_drone_racing.control.ac_mpc.ppo import (
    PPOConfig,
    RunningStats,
    Transition,
    approx_kl,
    bounded_log_std,
    gae,
    gaussian_log_prob,
    schedule_at,
)
from lsy_drone_racing.control.ac_mpc.reward import (
    CLIMB_REWARD,
    CRASH_REWARD,
    GATE_REWARD,
    MISS_REWARD,
    PROGRESS_COEF,
    Events,
    new_milestones,
    plane_crossing,
    step_reward,
)
from lsy_drone_racing.control.ac_mpc.warm_start import (
    OUTPUT_LAYER,
    fit_output_layer,
    param_groups,
    stretch_stages,
    warm_start_params,
)

if TYPE_CHECKING:
    from lsy_drone_racing.control.ac_mpc.model import ModelParams

DRONE = "cf21B_500"
DT = 0.02


@pytest.fixture(scope="module")
def model() -> ModelParams:
    return load_model_params(DRONE)


def random_state(rng: np.random.Generator) -> jnp.ndarray:
    pos = rng.uniform(-1, 1, 3)
    rpy = rng.uniform(-0.5, 0.5, 3)
    vel = rng.uniform(-2, 2, 3)
    drpy = rng.uniform(-2, 2, 3)
    return jnp.asarray(np.concatenate((pos, rpy, vel, drpy)), dtype=jnp.float32)


def drone_obs(n_obstacles: int = 4) -> dict[str, jnp.ndarray]:
    """A drone at the origin before a forward gate at x = 1 and a reverse gate at y = 1."""
    gates_quat = R.from_euler("z", [[0.0], [np.pi / 2]]).as_quat()
    return {
        "pos": jnp.zeros(3),
        "quat": jnp.asarray(R.from_euler("xyz", [0.1, -0.2, 0.3]).as_quat()),
        "vel": jnp.array([1.0, 0.0, 0.0]),
        "ang_vel": jnp.array([0.1, 0.2, 0.3]),
        "n_gates_passed": jnp.asarray(0),
        "gate_sequence": jnp.array([0, 1]),
        "gate_sequence_direction": jnp.array([1, -1]),
        "gates_pos": jnp.array([[1.0, 0.0, 1.0], [1.0, 1.0, 1.0]]),
        "gates_quat": jnp.asarray(gates_quat),
        "obstacles_pos": jnp.asarray(
            [[0.5, 0.1, 1.5], [3.0, 3.0, 1.5], [1.0, 0.5, 1.5], [-2.0, 0.0, 1.5]][:n_obstacles]
        ),
    }


# region Model


@pytest.mark.unit
def test_state_derivative_matches_crazyflow(model: ModelParams) -> None:
    params = load_params(Dynamics.so_rpy, DRONE)
    rng = np.random.default_rng(0)
    for _ in range(5):
        x = random_state(rng)
        u = jnp.asarray(rng.uniform([-0.5, -0.5, -0.5, 0.1], [0.5, 0.5, 0.5, 0.7]), jnp.float32)
        expected = dynamics_euler(
            x[:3],
            x[3:6],
            x[6:9],
            x[9:12],
            u,
            mass=params["mass"],
            gravity_vec=params["gravity_vec"],
            acc_coef=params["acc_coef"],
            cmd_f_coef=params["cmd_f_coef"],
            rpy_coef=params["rpy_coef"],
            rpy_rates_coef=params["rpy_rates_coef"],
            cmd_rpy_coef=params["cmd_rpy_coef"],
        )
        np.testing.assert_allclose(
            state_derivative(x, u, model), np.concatenate(expected), rtol=1e-5, atol=1e-5
        )


@pytest.mark.unit
def test_body_z_axis_matches_scipy() -> None:
    rpy = np.array([0.3, -0.4, 1.2])
    expected = R.from_euler("xyz", rpy).as_matrix()[:, 2]
    np.testing.assert_allclose(body_z_axis(jnp.asarray(rpy)), expected, atol=1e-6)


@pytest.mark.unit
def test_hover_thrust_holds_the_weight(model: ModelParams) -> None:
    x = jnp.zeros(12)
    u = jnp.array([0.0, 0.0, 0.0, hover_thrust(model)])
    np.testing.assert_allclose(state_derivative(x, u, model), np.zeros(12), atol=1e-5)


@pytest.mark.unit
def test_action_normalization_round_trip(model: ModelParams) -> None:
    u = jnp.array([0.2, -0.3, 0.1, 0.5])
    np.testing.assert_allclose(denormalize_action(normalize_action(u, model), model), u, atol=1e-6)
    np.testing.assert_allclose(denormalize_action(jnp.full(4, 5.0), model), model.action_high)


# region iLQR


def brute_force_first_input(
    x0: jnp.ndarray,
    cost_diag: jnp.ndarray,
    cost_lin: jnp.ndarray,
    model: ModelParams,
    fixed_thrust: float | None = None,
) -> np.ndarray:
    """Minimize the linearized problem over all inputs at once with a dense quadratic program.

    With `fixed_thrust`, the first input's thrust is held at that value.
    """
    T = cost_diag.shape[0]
    us = nominal_inputs(x0, T, model)
    xs = rollout(x0, us, model, DT)
    F = np.asarray(linearize(xs, us, model, DT))
    taus = np.concatenate((xs, us), axis=-1)
    # tau deviations as a linear function of the input deviations du (T * 4): dtau_t = M_t du
    n_du = 4 * T
    M = []
    dx = np.zeros((12, n_du))
    for t in range(T):
        du = np.zeros((4, n_du))
        du[:, 4 * t : 4 * t + 4] = np.eye(4)
        M.append(np.vstack((dx, du)))
        dx = F[t] @ M[t]
    H = sum(M[t].T @ np.diag(cost_diag[t]) @ M[t] for t in range(T))
    g = sum(M[t].T @ (np.asarray(cost_diag[t]) * taus[t] + cost_lin[t]) for t in range(T))
    if fixed_thrust is None:
        du = -np.linalg.solve(H, g)
        return np.asarray(us[0]) + du[:4]
    thrust_step = fixed_thrust - float(us[0, 3])
    free = np.delete(np.arange(n_du), 3)
    du = np.zeros(n_du)
    du[3] = thrust_step
    du[free] = -np.linalg.solve(H[np.ix_(free, free)], g[free] + H[free, 3] * thrust_step)
    return np.asarray(us[0]) + du[:4]


@pytest.mark.unit
@pytest.mark.parametrize("horizon", [2, 5])
def test_ilqr_solves_the_linearized_problem(model: ModelParams, horizon: int) -> None:
    rng = np.random.default_rng(1)
    x0 = random_state(rng).at[:3].set(0.0)
    cost_diag = jnp.asarray(rng.uniform(0.1, 10.0, (horizon, TAU_DIM)), jnp.float32)
    cost_lin = jnp.asarray(rng.uniform(-1.0, 1.0, (horizon, TAU_DIM)), jnp.float32)
    jax.config.update("jax_enable_x64", True)
    try:
        args = (jnp.float64(x0), jnp.float64(cost_diag), jnp.float64(cost_lin))
        u0 = solve(*args, model, DT)
        expected = brute_force_first_input(*args, model)
    finally:
        jax.config.update("jax_enable_x64", False)
    np.testing.assert_allclose(u0, expected, rtol=1e-6, atol=1e-8)


@pytest.mark.unit
def test_ilqr_gradient_matches_finite_differences(model: ModelParams) -> None:
    rng = np.random.default_rng(2)
    x0 = random_state(rng).at[:3].set(0.0)
    cost_diag = jnp.asarray(rng.uniform(0.5, 5.0, (2, TAU_DIM)))
    cost_lin = jnp.asarray(rng.uniform(-1.0, 1.0, (2, TAU_DIM)))
    jax.config.update("jax_enable_x64", True)
    try:
        x0, cost_diag, cost_lin = map(jnp.float64, (x0, cost_diag, cost_lin))

        def f(diag: jnp.ndarray, lin: jnp.ndarray) -> jnp.ndarray:
            return jnp.sum(solve(x0, diag, lin, model, DT) * jnp.array([1.0, -2.0, 0.5, 3.0]))

        grad_diag, grad_lin = jax.grad(f, argnums=(0, 1))(cost_diag, cost_lin)
        eps = 1e-6
        for t, i in [(0, 3), (0, 15), (1, 7), (1, 12)]:
            e = jnp.zeros_like(cost_lin).at[t, i].set(eps)
            fd_lin = (f(cost_diag, cost_lin + e) - f(cost_diag, cost_lin - e)) / (2 * eps)
            fd_diag = (f(cost_diag + e, cost_lin) - f(cost_diag - e, cost_lin)) / (2 * eps)
            np.testing.assert_allclose(grad_lin[t, i], fd_lin, rtol=1e-5, atol=1e-8)
            np.testing.assert_allclose(grad_diag[t, i], fd_diag, rtol=1e-5, atol=1e-8)
    finally:
        jax.config.update("jax_enable_x64", False)


def thrust_demanding_costs(
    rng: np.random.Generator, horizon: int
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Random stage costs whose linear term on the first thrust asks for much more than hover."""
    cost_diag = jnp.asarray(rng.uniform(0.5, 5.0, (horizon, TAU_DIM)))
    cost_lin = jnp.asarray(rng.uniform(-1.0, 1.0, (horizon, TAU_DIM)))
    return cost_diag, cost_lin.at[0, THRUST_INDEX].set(-20.0)


@pytest.mark.unit
@pytest.mark.parametrize("horizon", [2, 5])
def test_thrust_cap_fixes_the_thrust_and_reoptimizes_the_angles(
    model: ModelParams, horizon: int
) -> None:
    rng = np.random.default_rng(3)
    x0 = random_state(rng).at[:3].set(0.0)
    jax.config.update("jax_enable_x64", True)
    try:
        x0 = jnp.float64(x0)
        cost_diag, cost_lin = map(jnp.float64, thrust_demanding_costs(rng, horizon))
        free = solve(x0, cost_diag, cost_lin, model, DT)
        cap = 0.5 * (float(free[3]) + hover_thrust(model))
        assert hover_thrust(model) < cap < float(free[3])
        capped = solve(x0, cost_diag, cost_lin, model, DT, cap)
        expected = brute_force_first_input(x0, cost_diag, cost_lin, model, fixed_thrust=cap)
    finally:
        jax.config.update("jax_enable_x64", False)
    np.testing.assert_allclose(capped[3], cap)
    np.testing.assert_allclose(capped, expected, rtol=1e-6, atol=1e-8)
    assert not np.allclose(capped[:3], free[:3])  # The angles adapt to the missing thrust


@pytest.mark.unit
def test_inactive_thrust_cap_changes_nothing(model: ModelParams) -> None:
    rng = np.random.default_rng(4)
    x0 = random_state(rng).at[:3].set(0.0)
    cost_diag, cost_lin = thrust_demanding_costs(rng, 2)
    free = solve(x0, cost_diag, cost_lin, model, DT)
    np.testing.assert_array_equal(
        solve(x0, cost_diag, cost_lin, model, DT, float(free[3]) + 0.1), free
    )


@pytest.mark.unit
def test_thrust_capped_solve_is_differentiable(model: ModelParams) -> None:
    rng = np.random.default_rng(5)
    x0 = random_state(rng).at[:3].set(0.0)
    cost_diag, cost_lin = thrust_demanding_costs(rng, 2)
    cap = 0.5 * (float(solve(x0, cost_diag, cost_lin, model, DT)[3]) + hover_thrust(model))

    def f(lin: jnp.ndarray) -> jnp.ndarray:
        return jnp.sum(solve(x0, cost_diag, lin, model, DT, cap))

    grad = jax.grad(f)(cost_lin)
    assert np.all(np.isfinite(grad))
    assert np.any(grad != 0.0)


@pytest.mark.unit
def test_cap_thrust_clips_only_above_the_cap(model: ModelParams) -> None:
    limit = float(model.action_high[3])
    u = jnp.array([[0.1, 0.2, 0.3, 0.9 * limit], [0.1, 0.2, 0.3, 0.5 * limit]])
    capped = cap_thrust(u, model, 0.8)
    np.testing.assert_allclose(capped[:, 3], [0.8 * limit, 0.5 * limit], rtol=1e-6)
    np.testing.assert_array_equal(capped[:, :3], u[:, :3])
    np.testing.assert_array_equal(cap_thrust(u, model, None), u)


@pytest.mark.unit
def test_thrust_cap_needs_an_mpc(model: ModelParams) -> None:
    with pytest.raises(ValueError, match="AC-MLP"):
        build_actor("mlp", 2, model, DT, thrust_cap=0.8)


@pytest.mark.unit
def test_initial_cost_map_hovers(model: ModelParams) -> None:
    """At the cost map's initial outputs (sigmoid 0.5) the MPC commands hover at rest."""
    cost_diag, cost_lin = cost_from_outputs(jnp.zeros((2, 2 * TAU_DIM)), hover_thrust(model))
    u0 = solve(jnp.zeros(12), cost_diag, cost_lin, model, DT)
    np.testing.assert_allclose(u0, [0.0, 0.0, 0.0, hover_thrust(model)], atol=1e-4)


@pytest.mark.unit
def test_cost_bounds() -> None:
    cost_diag, cost_lin = cost_from_outputs(jnp.full((2, 2 * TAU_DIM), 50.0), 0.45)
    assert jnp.all(cost_diag <= 0.1 + 1e5)
    assert jnp.all(cost_diag >= 0.1)
    assert jnp.all(jnp.abs(jnp.delete(cost_lin, THRUST_INDEX, axis=1)) <= 0.5e5)
    assert jnp.all(cost_lin[:, THRUST_INDEX] < 0)


@pytest.mark.unit
@pytest.mark.parametrize("mode", ["mpc", "mlp"])
def test_actor_mean_is_finite_and_differentiable(model: ModelParams, mode: str) -> None:
    net, mean = build_actor(mode, 2, model, DT)
    obs = jnp.ones(N_OBS)
    params = net.init(jax.random.key(0), obs)
    x0 = jnp.zeros(12)
    out = mean(params, obs, x0)
    assert out.shape == (4,)
    grads = jax.grad(lambda p: jnp.sum(mean(p, obs, x0)))(params)
    leaves = jax.tree.leaves(grads)
    assert all(jnp.all(jnp.isfinite(g)) for g in leaves)
    assert any(jnp.any(g != 0) for g in leaves)


@pytest.mark.unit
def test_unknown_actor_mode_raises(model: ModelParams) -> None:
    with pytest.raises(ValueError, match="Unknown actor mode"):
        build_actor("transformer", 2, model, DT)


# region Observation


@pytest.mark.unit
def test_rotation_conversions_match_scipy() -> None:
    rot = R.from_euler("xyz", [0.4, -0.3, 2.5])
    quat = jnp.asarray(rot.as_quat())
    np.testing.assert_allclose(quat_to_matrix(quat), rot.as_matrix(), atol=1e-6)
    np.testing.assert_allclose(matrix_to_rpy(quat_to_matrix(quat)), rot.as_euler("xyz"), atol=1e-5)
    ang_vel = np.array([0.5, -1.0, 2.0])
    expected = ang_vel2rpy_rates(rot.as_quat(), ang_vel)
    np.testing.assert_allclose(rpy_rates(jnp.asarray(rot.as_euler("xyz")), ang_vel), expected, 1e-5)


@pytest.mark.unit
def test_mpc_state_is_relative_to_the_drone() -> None:
    obs = drone_obs() | {"pos": jnp.array([1.0, 2.0, 3.0])}
    x = mpc_state(obs)
    np.testing.assert_allclose(x[:3], 0.0)
    np.testing.assert_allclose(x[3:6], [0.1, -0.2, 0.3], atol=1e-6)
    np.testing.assert_allclose(x[6:9], obs["vel"])


@pytest.mark.unit
def test_reverse_pass_frame_points_against_the_gate_axis() -> None:
    quat = jnp.asarray(R.from_euler("z", 0.5).as_quat())
    forward = pass_frame(quat, 1.0)
    reverse = pass_frame(quat, -1.0)
    np.testing.assert_allclose(reverse[:, 0], -forward[:, 0], atol=1e-6)
    np.testing.assert_allclose(reverse[:, 2], forward[:, 2], atol=1e-6)
    corners = gate_corners(jnp.zeros(3), forward)
    np.testing.assert_allclose(jnp.abs(corners[:, 2]), 0.2, atol=1e-6)
    np.testing.assert_allclose(corners @ forward[:, 0], 0.0, atol=1e-6)


@pytest.mark.unit
def test_target_gates_stay_at_the_last_gate() -> None:
    obs = drone_obs()
    assert [int(i) for i in target_gates(obs)] == [0, 1]
    assert [int(i) for i in target_gates(obs | {"n_gates_passed": jnp.asarray(1)})] == [1, 1]
    assert [int(i) for i in target_gates(obs | {"n_gates_passed": jnp.asarray(2)})] == [1, 1]


@pytest.mark.unit
def test_obstacle_features_select_the_nearest_to_the_path() -> None:
    obs = drone_obs()
    path = jnp.array([[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0]])
    features = obstacle_features(obs, path).reshape(N_OBSTACLES, 3)
    # Obstacle 2 (on the second segment) first, then obstacle 0 (0.1 m from the first)
    np.testing.assert_allclose(features[0], [1.0, 0.5, 1.0], atol=1e-6)
    np.testing.assert_allclose(features[1], [0.5, 0.1, 1.0], atol=1e-6)


@pytest.mark.unit
def test_obstacle_features_mask_far_and_missing_obstacles() -> None:
    obs = drone_obs(n_obstacles=1) | {"obstacles_pos": jnp.array([[3.0, 3.0, 1.5]])}
    path = jnp.array([[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0]])
    np.testing.assert_allclose(obstacle_features(obs, path), 0.0)


@pytest.mark.unit
def test_policy_observation_layout() -> None:
    obs = drone_obs()
    vec = policy_observation(obs)
    assert vec.shape == (N_OBS,)
    np.testing.assert_allclose(vec[:3], obs["vel"])
    corners1 = vec[12:24].reshape(4, 3)
    np.testing.assert_allclose(corners1[:, 0], 1.0, atol=1e-6)  # Gate plane at x = 1
    assert jnp.all(jnp.isfinite(vec))


# region Reward


@pytest.mark.unit
def test_plane_crossing_inside_and_outside_the_opening() -> None:
    rot = jnp.eye(3)
    gate = jnp.zeros(3)
    crossed, radius = plane_crossing(
        jnp.array([-0.1, 0.0, 0.1]), jnp.array([0.1, 0.0, 0.1]), gate, rot
    )
    assert crossed
    np.testing.assert_allclose(radius, 0.1, atol=1e-6)
    crossed, radius = plane_crossing(
        jnp.array([-0.1, 0.6, 0.0]), jnp.array([0.1, 0.6, 0.0]), gate, rot
    )
    assert crossed
    np.testing.assert_allclose(radius, 0.6, atol=1e-6)
    crossed, _ = plane_crossing(jnp.array([0.1, 0.0, 0.0]), jnp.array([-0.1, 0.0, 0.0]), gate, rot)
    assert not crossed  # Against the passing direction


@pytest.mark.unit
def test_step_reward_cases() -> None:
    prev, pos, target = jnp.zeros(3), jnp.array([0.1, 0.0, 0.0]), jnp.array([1.0, 0.0, 0.0])
    ang_vel = jnp.array([0.0, 0.0, 1.0])
    no = jnp.asarray(False)
    yes = jnp.asarray(True)
    zero = jnp.asarray(0)
    dense = step_reward(prev, pos, target, ang_vel, zero, Events(no, no, no, no, no))
    np.testing.assert_allclose(dense, PROGRESS_COEF * 0.1 - 0.01, atol=1e-6)
    assert (
        step_reward(prev, pos, target, ang_vel, zero, Events(no, no, yes, no, no)) == CRASH_REWARD
    )
    assert step_reward(prev, pos, target, ang_vel, zero, Events(no, no, no, yes, no)) == MISS_REWARD
    assert (
        step_reward(prev, pos, target, ang_vel, zero, Events(no, no, no, no, yes)) == CRASH_REWARD
    )
    assert step_reward(prev, pos, target, ang_vel, zero, Events(yes, no, no, no, no)) == GATE_REWARD
    # A crash dominates everything else
    assert (
        step_reward(prev, pos, target, ang_vel, zero, Events(yes, yes, yes, no, no)) == CRASH_REWARD
    )


@pytest.mark.unit
def test_height_milestones_count_once() -> None:
    assert new_milestones(jnp.asarray(0.0), jnp.asarray(0.05)) == 0
    assert new_milestones(jnp.asarray(0.0), jnp.asarray(0.15)) == 1
    assert new_milestones(jnp.asarray(0.15), jnp.asarray(0.5)) == 2  # 0.2 and 0.4
    assert new_milestones(jnp.asarray(0.5), jnp.asarray(0.3)) == 0  # Already reached
    assert new_milestones(jnp.asarray(0.6), jnp.asarray(1.0)) == 0  # Mid-track start above


@pytest.mark.unit
def test_climb_bonus_adds_except_on_crash() -> None:
    prev, pos, target = jnp.zeros(3), jnp.array([0.0, 0.0, 0.1]), jnp.array([0.0, 0.0, 1.0])
    ang_vel = jnp.zeros(3)
    no, yes, two = jnp.asarray(False), jnp.asarray(True), jnp.asarray(2)
    plain = step_reward(prev, pos, target, ang_vel, jnp.asarray(0), Events(no, no, no, no, no))
    bonus = step_reward(prev, pos, target, ang_vel, two, Events(no, no, no, no, no))
    np.testing.assert_allclose(bonus - plain, 2 * CLIMB_REWARD, atol=1e-6)
    crash = step_reward(prev, pos, target, ang_vel, two, Events(no, no, yes, no, no))
    assert crash == CRASH_REWARD


# region PPO


@pytest.mark.unit
def test_running_stats_match_numpy() -> None:
    rng = np.random.default_rng(3)
    data = rng.normal(2.0, 3.0, (300, 5))
    stats = RunningStats.create(5)
    for chunk in np.split(data, 3):
        stats = stats.update(jnp.asarray(chunk))
    np.testing.assert_allclose(stats.mean, data.mean(0), rtol=1e-4)
    np.testing.assert_allclose(stats.var, data.var(0), rtol=1e-3)


@pytest.mark.unit
def test_gae_matches_a_loop() -> None:
    rng = np.random.default_rng(4)
    T, E = 6, 3
    reward = rng.normal(size=(T, E))
    value = rng.normal(size=(T, E))
    done = (rng.uniform(size=(T, E)) < 0.3).astype(float)
    last = rng.normal(size=E)
    active = jnp.ones((T, E))
    t = Transition(
        None, None, None, None, jnp.asarray(value), jnp.asarray(reward), jnp.asarray(done), active
    )
    adv = gae(t, jnp.asarray(last), 0.9, 0.8)
    expected = np.zeros((T, E))
    next_adv, next_value = np.zeros(E), last
    for i in reversed(range(T)):
        delta = reward[i] + 0.9 * next_value * (1 - done[i]) - value[i]
        next_adv = delta + 0.9 * 0.8 * (1 - done[i]) * next_adv
        expected[i] = next_adv
        next_value = value[i]
    np.testing.assert_allclose(adv, expected, rtol=1e-5)


@pytest.mark.unit
def test_log_std_floor() -> None:
    params = {"log_std": jnp.array([-5.0, -1.0, -2.0, 0.5])}
    np.testing.assert_allclose(bounded_log_std(params, -2.0), [-2.0, -1.0, -2.0, 0.5])


# region Mid-track starts


XY_LOW = jnp.array([-2.3, -1.55])
XY_HIGH = jnp.array([2.3, 1.55])


@pytest.mark.unit
def test_start_before_gate_flies_towards_the_gate() -> None:
    gate = jnp.array([0.5, 0.2, 1.0])
    rot = pass_frame(jnp.asarray(R.from_euler("z", 0.8).as_quat()), -1.0)
    for key in jax.random.split(jax.random.key(0), 20):
        pos, vel = start_before_gate(key, gate, rot, XY_LOW, XY_HIGH)
        local = rot.T @ (pos - gate)
        assert START_DISTANCE[0] <= -local[0] <= START_DISTANCE[1]
        assert jnp.all(jnp.abs(local[1:]) <= START_OFFSET + 1e-6)
        speed = jnp.linalg.norm(vel)
        assert START_SPEED[0] <= speed <= START_SPEED[1] + 1e-6
        np.testing.assert_allclose(vel, speed * rot[:, 0], atol=1e-6)


@pytest.mark.unit
def test_start_before_gate_stays_within_bounds() -> None:
    """A reverse pass of a gate at x = 2 m starts on its +x side, at most up to the bound."""
    gate = jnp.array([2.0, 0.0, 0.67])
    rot = pass_frame(jnp.asarray(R.from_euler("z", 0.0).as_quat()), -1.0)
    for key in jax.random.split(jax.random.key(1), 20):
        pos, _ = start_before_gate(key, gate, rot, XY_LOW, XY_HIGH)
        assert gate[0] < pos[0] <= XY_HIGH[0] + 1e-6
        assert XY_LOW[1] - START_OFFSET <= pos[1] <= XY_HIGH[1] + START_OFFSET


@pytest.mark.unit
def test_outside_limits_ignores_the_floor() -> None:
    low, high = jnp.array([-2.5, -1.75, -0.001]), jnp.array([2.5, 1.75, 2.0])
    assert not outside_limits(jnp.array([2.4, -1.7, 1.9]), low, high)
    assert not outside_limits(jnp.array([0.0, 0.0, -0.01]), low, high)  # On the floor
    assert outside_limits(jnp.array([2.6, 0.0, 1.0]), low, high)
    assert outside_limits(jnp.array([0.0, -1.8, 1.0]), low, high)
    assert outside_limits(jnp.array([0.0, 0.0, 2.1]), low, high)


@pytest.mark.unit
def test_hover_rotor_speed_carries_the_weight() -> None:
    p = load_params(Dynamics.first_principles, DRONE)
    k0, k1, k2 = np.asarray(p["rpm2thrust"], dtype=float)
    rpm = hover_rotor_speed(DRONE)
    thrust = 4 * (k0 + k1 * rpm + k2 * rpm**2)
    np.testing.assert_allclose(
        thrust, float(p["mass"]) * -float(np.asarray(p["gravity_vec"])[-1]), rtol=1e-6
    )


@pytest.mark.unit
def test_approx_kl_matches_gaussian_kl() -> None:
    """For many samples, the estimate approaches the exact KL of two Gaussians."""
    old_mean, new_mean, std = 0.0, 0.3, 1.0
    actions = jax.random.normal(jax.random.key(0), (200_000, 1)) * std + old_mean
    log_std = jnp.zeros(1)
    old = gaussian_log_prob(actions, jnp.full((1,), old_mean), log_std)
    new = gaussian_log_prob(actions, jnp.full((1,), new_mean), log_std)
    exact = (new_mean - old_mean) ** 2 / (2 * std**2)
    np.testing.assert_allclose(approx_kl(new, old), exact, rtol=0.05)
    np.testing.assert_allclose(approx_kl(old, old), 0.0, atol=1e-7)


@pytest.mark.unit
def test_reward_scale_keeps_the_sign() -> None:
    stats = RunningStats.create(1).update(jnp.array([[2.0], [-2.0], [6.0], [-6.0]]))
    scaled = stats.scale(jnp.array([[4.0], [-4.0]]))
    np.testing.assert_allclose(scaled[:, 0], [4.0, -4.0] / np.sqrt(stats.var[0] + 1e-8), rtol=1e-5)


@pytest.mark.unit
def test_schedule_interpolates_linearly() -> None:
    config = PPOConfig(lr_start=1e-3, lr_end=1e-5, min_log_std_start=-2.0, min_log_std_end=-3.0)
    start, middle, end = (schedule_at(f, config) for f in (0.0, 0.5, 1.0))
    np.testing.assert_allclose([start.lr, end.lr], [1e-3, 1e-5], rtol=1e-6)
    np.testing.assert_allclose(
        [start.min_log_std, middle.min_log_std, end.min_log_std], [-2.0, -2.5, -3.0]
    )


@pytest.mark.unit
def test_ranking_prefers_wins_then_finishes_then_gates_then_speed() -> None:
    assert ranking_key(0.5, 10.0, 25.0, 0.5) > ranking_key(0.4, 20.0, 18.0, 0.4)
    assert ranking_key(0.0, 3.0, float("nan"), 0.0) > ranking_key(0.0, 2.0, float("nan"), 0.0)
    assert ranking_key(0.5, 20.0, 18.0, 0.5) > ranking_key(0.5, 20.0, 19.0, 0.5)
    assert ranking_key(0.1, 5.0, 30.0, 0.1) > ranking_key(0.1, 5.0, float("nan"), 0.1)
    assert ranking_key(0.5, 10.0, 25.0, 0.4) > ranking_key(0.9, 20.0, 18.0, 0.3)


# region Warm start


@pytest.mark.unit
def test_stretch_stages_repeats_the_last_stage() -> None:
    block = 2 * TAU_DIM
    x = jnp.concatenate([jnp.full((3, block), 1.0), jnp.full((3, block), 2.0)], axis=-1)
    y = stretch_stages(x, 2, 4).reshape(3, 4, block)
    np.testing.assert_allclose(y[:, :, 0], [[1, 2, 2, 2]] * 3)
    np.testing.assert_allclose(stretch_stages(x, 2, 2), x)


@pytest.mark.unit
def test_warm_start_keeps_hidden_layers_and_first_stages(model: ModelParams) -> None:
    actor, _ = build_actor("mpc", 2, model, 0.02)
    obs = jnp.ones(N_OBS)
    saved = {"actor": actor.init(jax.random.key(0), obs), "critic": {"w": jnp.ones(2)}}
    saved["log_std"] = jnp.full(4, -2.5)
    params = warm_start_params(saved, 2, 5)
    long_actor, _ = build_actor("mpc", 5, model, 0.02)
    cost_short = actor.apply(saved["actor"], obs)
    cost_long = long_actor.apply(params["actor"], obs)
    for short, long in zip(cost_short, cost_long, strict=True):
        assert long.shape == (5, TAU_DIM)
        np.testing.assert_allclose(long[:2], short, rtol=1e-6)
        np.testing.assert_allclose(long[2:], jnp.broadcast_to(short[1], (3, TAU_DIM)), rtol=1e-6)
    np.testing.assert_allclose(params["log_std"], saved["log_std"])
    is_actor, is_kept = param_groups(params)
    kept = is_kept["actor"]["params"]["MLP_0"]
    assert kept[OUTPUT_LAYER]["kernel"] == 0.0
    assert kept["Dense_0"]["kernel"] == 1.0
    assert is_actor["actor"]["params"]["MLP_0"][OUTPUT_LAYER]["kernel"] == 1.0
    assert is_actor["critic"]["w"] == 0.0
    np.testing.assert_allclose(is_actor["log_std"], 1.0)


@pytest.mark.unit
def test_fit_output_layer_reproduces_targets(model: ModelParams) -> None:
    actor, mean = build_actor("mpc", 3, model, 0.02)
    obs = jax.random.normal(jax.random.key(1), (64, N_OBS))
    states = jnp.zeros((64, 12)).at[:, 2].set(1.0)
    params = {"actor": actor.init(jax.random.key(0), obs[0])}
    target = jnp.tile(jnp.array([0.1, -0.1, 0.0, 0.2]), (64, 1))
    fitted, losses = fit_output_layer(
        mean, params, (obs, states, target), jax.random.key(2), 300, 64
    )
    assert losses[-1] < 0.1 * losses[0]
    hidden = params["actor"]["params"]["MLP_0"]["Dense_0"]["kernel"]
    np.testing.assert_allclose(fitted["actor"]["params"]["MLP_0"]["Dense_0"]["kernel"], hidden)
