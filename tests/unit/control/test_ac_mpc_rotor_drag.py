"""Tests of AC-MPC with the so_rpy_rotor_drag MPC model and of the clearance crash rule."""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from crazyflow.dynamics import Dynamics, load_params
from crazyflow.dynamics.so_rpy_rotor_drag.dynamics import dynamics_euler
from scipy.spatial.transform import Rotation as R

from lsy_drone_racing.control.ac_mpc import checkpoint
from lsy_drone_racing.control.ac_mpc.clearance import (
    DRONE_HALF_HEIGHT,
    DRONE_REACH,
    POLE_RADIUS,
    gate_clearance,
    gate_stands,
    obstacle_clearance,
    too_close,
)
from lsy_drone_racing.control.ac_mpc.ilqr import solve
from lsy_drone_racing.control.ac_mpc.model import (
    ROTOR_DRAG,
    ModelParams,
    hover_thrust,
    load_model_params,
    state_derivative,
    state_size,
    thrust_estimate_start,
    update_thrust_estimate,
)
from lsy_drone_racing.control.ac_mpc.networks import TAU_DIM, cost_from_outputs
from lsy_drone_racing.control.ac_mpc.ppo import RunningStats

REPO = Path(__file__).parents[3]
CONFIG = REPO / "config/real_track.toml"
POLICY_DIR = REPO / "lsy_drone_racing/control/assets/ac_mpc"
DRONE = "cf21B_500"
DT = 0.02
CLEARANCE = (0.03, 0.05)  # Gates, poles (m)
STAND = jnp.array([True])


@pytest.fixture(scope="module")
def rotor_model() -> ModelParams:
    return load_model_params(DRONE, ROTOR_DRAG)


@pytest.fixture(scope="module")
def so_rpy_model() -> ModelParams:
    return load_model_params(DRONE)


def drone_obs() -> dict[str, jnp.ndarray]:
    """A tilted drone at the origin before a forward gate at x = 1."""
    return {
        "pos": jnp.zeros(3),
        "quat": jnp.asarray(R.from_euler("xyz", [0.1, -0.2, 0.3]).as_quat()),
        "vel": jnp.array([1.0, 0.0, 0.0]),
        "ang_vel": jnp.array([0.1, 0.2, 0.3]),
        "n_gates_passed": jnp.asarray(0),
        "gate_sequence": jnp.array([0]),
        "gate_sequence_direction": jnp.array([1]),
        "gates_pos": jnp.array([[1.0, 0.0, 1.0]]),
        "gates_quat": jnp.array([[0.0, 0.0, 0.0, 1.0]]),
        "obstacles_pos": jnp.array([[0.5, 0.3, 1.5], [3.0, 3.0, 1.5]]),
    }


# region Model


@pytest.mark.unit
def test_rotor_drag_derivative_matches_crazyflow(rotor_model: ModelParams) -> None:
    params = load_params(Dynamics.so_rpy_rotor_drag, DRONE)
    rng = np.random.default_rng(0)
    for _ in range(5):
        x = rng.uniform(
            [-1, -1, -1, -0.5, -0.5, -0.5, -2, -2, -2, -2, -2, -2, 0.1],
            [1, 1, 1, 0.5, 0.5, 0.5, 2, 2, 2, 2, 2, 2, 0.7],
        )
        x = jnp.asarray(x, dtype=jnp.float32)
        u = jnp.asarray(rng.uniform([-0.5, -0.5, -0.5, 0.1], [0.5, 0.5, 0.5, 0.7]), jnp.float32)
        expected = dynamics_euler(
            x[:3],
            x[3:6],
            x[6:9],
            x[9:12],
            u,
            x[12:13],
            mass=params["mass"],
            gravity_vec=params["gravity_vec"],
            thrust_dyn_coef=params["thrust_dyn_coef"],
            acc_coef=params["acc_coef"],
            cmd_f_coef=params["cmd_f_coef"],
            rpy_coef=params["rpy_coef"],
            rpy_rates_coef=params["rpy_rates_coef"],
            cmd_rpy_coef=params["cmd_rpy_coef"],
            drag_matrix=params["drag_matrix"],
        )
        np.testing.assert_allclose(
            state_derivative(x, u, rotor_model), np.concatenate(expected), rtol=1e-5, atol=1e-5
        )


@pytest.mark.unit
def test_rotor_drag_hover_is_an_equilibrium(rotor_model: ModelParams) -> None:
    hover = hover_thrust(rotor_model)
    x = jnp.zeros(13).at[12].set(hover)
    u = jnp.array([0.0, 0.0, 0.0, hover])
    np.testing.assert_allclose(state_derivative(x, u, rotor_model), np.zeros(13), atol=1e-5)


@pytest.mark.unit
def test_state_sizes(rotor_model: ModelParams, so_rpy_model: ModelParams) -> None:
    assert state_size(so_rpy_model) == 12
    assert state_size(rotor_model) == 13


@pytest.mark.unit
def test_unknown_dynamics_raises() -> None:
    with pytest.raises(ValueError, match="Unknown MPC dynamics"):
        load_model_params(DRONE, "first_principles")


@pytest.mark.unit
def test_thrust_estimate_follows_the_lag(rotor_model: ModelParams) -> None:
    """Holding a command, the estimate closes the gap as exp(-k t), as the model's lag does."""
    command, steps = 0.5, 10
    estimate = thrust_estimate_start(rotor_model, False)
    assert float(estimate) == 0.0
    for _ in range(steps):
        estimate = update_thrust_estimate(estimate, command, rotor_model, DT)
    expected = command * (1 - np.exp(-rotor_model.thrust_dyn_coef * DT * steps))
    np.testing.assert_allclose(estimate, expected, rtol=1e-5)
    airborne = thrust_estimate_start(rotor_model, True)
    np.testing.assert_allclose(airborne, hover_thrust(rotor_model), rtol=1e-6)


# region MPC


@pytest.mark.unit
def test_so_rpy_solve_ignores_a_thrust_estimate(so_rpy_model: ModelParams) -> None:
    rng = np.random.default_rng(1)
    cost_diag, cost_lin = cost_from_outputs(
        jnp.asarray(rng.normal(size=(2, 2 * TAU_DIM)), dtype=jnp.float32),
        hover_thrust(so_rpy_model),
    )
    x = jnp.asarray(rng.uniform(-0.5, 0.5, 12), dtype=jnp.float32)
    u12 = solve(x, cost_diag, cost_lin, so_rpy_model, DT)
    u13 = solve(jnp.append(x, 0.3), cost_diag, cost_lin, so_rpy_model, DT)
    np.testing.assert_allclose(u12, u13)


@pytest.mark.unit
def test_rotor_drag_initial_cost_map_hovers(rotor_model: ModelParams) -> None:
    """At the cost map's initial outputs, the rotor-drag MPC commands hover at a hover estimate."""
    hover = hover_thrust(rotor_model)
    cost_diag, cost_lin = cost_from_outputs(jnp.zeros((2, 2 * TAU_DIM)), hover)
    u0 = solve(jnp.zeros(13).at[12].set(hover), cost_diag, cost_lin, rotor_model, DT)
    np.testing.assert_allclose(u0, [0.0, 0.0, 0.0, hover], atol=1e-4)


@pytest.mark.unit
def test_rotor_drag_solve_is_differentiable(rotor_model: ModelParams) -> None:
    hover = hover_thrust(rotor_model)
    x = jnp.zeros(13).at[12].set(0.5 * hover).at[6].set(1.0)

    def thrust(z: jnp.ndarray) -> jnp.ndarray:
        cost_diag, cost_lin = cost_from_outputs(z, hover)
        return solve(x, cost_diag, cost_lin, rotor_model, DT)[3]

    grad = jax.grad(thrust)(jnp.zeros((2, 2 * TAU_DIM)))
    assert np.all(np.isfinite(grad))
    assert np.any(grad != 0)


@pytest.mark.unit
def test_rotor_drag_mpc_needs_the_thrust_estimate(rotor_model: ModelParams) -> None:
    """A low delayed thrust makes the MPC command more thrust to reach the same costs."""
    hover = hover_thrust(rotor_model)
    cost_diag, cost_lin = cost_from_outputs(jnp.zeros((2, 2 * TAU_DIM)), hover)
    at_hover = solve(jnp.zeros(13).at[12].set(hover), cost_diag, cost_lin, rotor_model, DT)
    spinning_up = solve(jnp.zeros(13), cost_diag, cost_lin, rotor_model, DT)
    assert spinning_up[3] > at_hover[3]


# region Clearance


@pytest.mark.unit
def test_gate_clearance_in_the_opening() -> None:
    """The drone reaches 10 cm sideways and 2 cm up and down; the opening's faces are 20 cm away."""
    gates_pos = jnp.array([[1.0, 2.0, 1.0]])
    gates_quat = jnp.array([[0.0, 0.0, 0.0, 1.0]])
    center = gate_clearance(jnp.array([1.0, 2.0, 1.0]), gates_pos, gates_quat, STAND)
    np.testing.assert_allclose(center, 0.2 - DRONE_REACH, atol=1e-6)
    sideways = gate_clearance(jnp.array([1.0, 2.05, 1.0]), gates_pos, gates_quat, STAND)
    np.testing.assert_allclose(sideways, 0.15 - DRONE_REACH, atol=1e-6)
    upwards = gate_clearance(jnp.array([1.0, 2.0, 1.15]), gates_pos, gates_quat, STAND)
    np.testing.assert_allclose(upwards, 0.05 - DRONE_HALF_HEIGHT, atol=1e-6)


@pytest.mark.unit
def test_gate_clearance_turns_with_the_gate() -> None:
    """A gate turned by 90 deg about z has its bars along the world x-axis."""
    gates_pos = jnp.zeros((1, 3))
    gates_quat = jnp.asarray(R.from_euler("z", [[np.pi / 2]]).as_quat())
    clearance = gate_clearance(jnp.array([0.05, 0.0, 0.0]), gates_pos, gates_quat, STAND)
    np.testing.assert_allclose(clearance, 0.15 - DRONE_REACH, atol=1e-6)
    # Before the gate along its passing direction (world y), 0.5 m from the frame's plane: the
    # side bars' inner edges are closest
    ahead = gate_clearance(jnp.array([0.0, 0.5, 0.0]), gates_pos, gates_quat, STAND)
    expected = np.hypot(0.49 - DRONE_REACH, 0.2 - DRONE_REACH)
    np.testing.assert_allclose(ahead, expected, atol=1e-6)


@pytest.mark.unit
def test_gate_clearance_counts_the_stand() -> None:
    gates_pos = jnp.array([[0.0, 0.0, 1.0]])
    gates_quat = jnp.array([[0.0, 0.0, 0.0, 1.0]])
    pos = jnp.array([0.2, 0.0, 0.2])
    clearance = gate_clearance(pos, gates_pos, gates_quat, STAND)
    np.testing.assert_allclose(clearance, 0.15 - DRONE_REACH, atol=1e-6)
    # Without a stand (a stacked gate), the closest part is the bottom bar's lower edge
    no_stand = gate_clearance(pos, gates_pos, gates_quat, jnp.array([False]))
    expected = np.hypot(0.19 - DRONE_REACH, 0.44 - DRONE_HALF_HEIGHT)
    np.testing.assert_allclose(no_stand, expected, atol=1e-6)


@pytest.mark.unit
def test_obstacle_clearance_along_and_above_the_pole() -> None:
    obstacles_pos = jnp.array([[1.0, 1.0, 1.5], [-2.0, 0.0, 1.5]])
    beside = obstacle_clearance(jnp.array([1.2, 1.0, 1.0]), obstacles_pos)
    np.testing.assert_allclose(beside, 0.2 - POLE_RADIUS - DRONE_REACH, atol=1e-6)
    above = obstacle_clearance(jnp.array([1.0, 1.0, 1.8]), obstacles_pos)
    np.testing.assert_allclose(above, 0.3 - POLE_RADIUS - DRONE_HALF_HEIGHT, atol=1e-6)


@pytest.mark.unit
def test_too_close_uses_separate_margins() -> None:
    gates_pos = jnp.array([[0.0, 0.0, 1.0]])
    gates_quat = jnp.array([[0.0, 0.0, 0.0, 1.0]])
    obstacles_pos = jnp.array([[2.0, 0.0, 1.5]])
    # Clearance 4 cm to the pole, 10 cm to the gate: too close for 5 cm, fine for 3 cm
    pos = jnp.array([2.0 - POLE_RADIUS - DRONE_REACH - 0.04, 0.0, 1.0])
    assert bool(too_close(pos, gates_pos, gates_quat, STAND, obstacles_pos, 0.03, 0.05))
    assert not bool(too_close(pos, gates_pos, gates_quat, STAND, obstacles_pos, 0.03, 0.03))
    centered = jnp.array([0.0, 0.0, 1.0])
    assert not bool(too_close(centered, gates_pos, gates_quat, STAND, obstacles_pos, 0.09, 0.05))
    assert bool(too_close(centered, gates_pos, gates_quat, STAND, obstacles_pos, 0.11, 0.05))


# region Checkpoints


@pytest.mark.unit
def test_old_checkpoint_loads_as_so_rpy_and_ignores_the_estimate() -> None:
    act, meta = checkpoint.load_policy(POLICY_DIR)
    assert "dynamics" not in meta
    assert checkpoint.dynamics(meta) == "so_rpy"
    np.testing.assert_allclose(act(drone_obs()), act(drone_obs(), 0.3))


@pytest.mark.unit
def test_rotor_drag_checkpoint_uses_the_estimate(tmp_path: Path) -> None:
    tree, meta = checkpoint.load(POLICY_DIR)
    stats = RunningStats(jnp.asarray(tree["obs_mean"]), jnp.asarray(tree["obs_var"]), 1.0)
    checkpoint.save(tmp_path, tree["params"], stats, meta | {"dynamics": ROTOR_DRAG})
    act, loaded_meta = checkpoint.load_policy(tmp_path)
    assert checkpoint.dynamics(loaded_meta) == ROTOR_DRAG
    assert not np.allclose(act(drone_obs(), 0.0), act(drone_obs(), 0.3))


@pytest.mark.unit
def test_rotor_drag_policy_is_no_opponent(tmp_path: Path) -> None:
    from lsy_drone_racing.control.ac_mpc.opponents import policy_opponent

    tree, meta = checkpoint.load(POLICY_DIR)
    stats = RunningStats(jnp.asarray(tree["obs_mean"]), jnp.asarray(tree["obs_var"]), 1.0)
    checkpoint.save(tmp_path, tree["params"], stats, meta | {"dynamics": ROTOR_DRAG})
    with pytest.raises(ValueError, match="not supported"):
        policy_opponent(tmp_path, (1,))


# region Env


def placed_beside_pole(state, distance: float):  # noqa: ANN001, ANN201
    """The state with drone 0 of world 0 at rest `distance` m from the first pole's surface."""
    data = state.data
    pole = data.obstacles_pos[0, 0]
    pos = pole + jnp.array([POLE_RADIUS + distance, 0.0, -0.5])
    states = data.sim_data.states
    states = states.replace(
        pos=states.pos.at[0, 0].set(pos),
        vel=states.vel.at[0, 0].set(0.0),
        quat=states.quat.at[0, 0].set(jnp.array([0.0, 0.0, 0.0, 1.0])),
        ang_vel=states.ang_vel.at[0, 0].set(0.0),
    )
    data = data.replace(
        sim_data=data.sim_data.replace(states=states),
        last_drone_pos=data.last_drone_pos.at[0, 0].set(pos),
    )
    return state._replace(data=data)


@pytest.mark.integration
@pytest.mark.parametrize("clearance", [None, CLEARANCE])
def test_env_crashes_a_drone_near_a_pole_only_with_clearance(
    clearance: tuple[float, float] | None,
) -> None:
    from lsy_drone_racing.control.ac_mpc.env import TrainEnv
    from lsy_drone_racing.utils import load_config

    env = TrainEnv(load_config(CONFIG), 1, 0, "cpu", track_start_prob=1.0, clearance=clearance)
    # Sphere 2 cm from the pole: the drone's box does not touch it
    state = placed_beside_pole(env.reset(), DRONE_REACH + 0.02)
    hover = hover_thrust(load_model_params(DRONE))
    _, _, info = env.step(state, jnp.array([[0.0, 0.0, 0.0, hover]]))
    assert bool(info.crashed[0]) == (clearance is not None)
    assert bool(info.too_close[0]) == (clearance is not None)


@pytest.mark.integration
@pytest.mark.parametrize("track_start_prob", [1.0, 0.0])
def test_env_appends_the_thrust_estimate(track_start_prob: float) -> None:
    from lsy_drone_racing.control.ac_mpc.env import TrainEnv
    from lsy_drone_racing.utils import load_config

    model = load_model_params(DRONE, ROTOR_DRAG)
    env = TrainEnv(
        load_config(CONFIG), 2, 0, "cpu", track_start_prob=track_start_prob, mpc_dynamics=ROTOR_DRAG
    )
    state = env.reset()
    _, states = env.observe(state)
    assert states.shape == (2, 13)
    start = 0.0 if track_start_prob == 1.0 else hover_thrust(model)
    np.testing.assert_allclose(states[:, 12], start, rtol=1e-6)
    command = 0.4
    state, _, _ = env.step(state, jnp.tile(jnp.array([0.0, 0.0, 0.0, command]), (2, 1)))
    _, states = env.observe(state)
    expected = update_thrust_estimate(jnp.full(2, start), command, model, DT)
    np.testing.assert_allclose(states[:, 12], expected, rtol=1e-5)


@pytest.mark.integration
def test_stacked_gate_has_no_stand() -> None:
    """On the real track, gate 2 stands on gate 1, whose opening its stand would cross."""
    from lsy_drone_racing.control.ac_mpc.env import TrainEnv
    from lsy_drone_racing.utils import load_config

    env = TrainEnv(load_config(CONFIG), 1, 0, "cpu")
    np.testing.assert_array_equal(gate_stands(env.core.sim.mj_model, 4), [True, False, True, True])


@pytest.mark.integration
def test_env_lets_a_drone_pass_the_lower_stacked_gate_centered() -> None:
    from lsy_drone_racing.control.ac_mpc.env import TrainEnv
    from lsy_drone_racing.utils import load_config

    env = TrainEnv(load_config(CONFIG), 1, 0, "cpu", track_start_prob=1.0, clearance=CLEARANCE)
    state = env.reset()
    data = state.data
    pos = data.gates_pos[0, 0] + jnp.array([-0.05, 0.0, 0.0])  # Just before the lower gate
    states = data.sim_data.states.replace(pos=data.sim_data.states.pos.at[0, 0].set(pos))
    data = data.replace(
        sim_data=data.sim_data.replace(states=states),
        last_drone_pos=data.last_drone_pos.at[0, 0].set(pos),
    )
    hover = hover_thrust(load_model_params(DRONE))
    _, _, info = env.step(state._replace(data=data), jnp.array([[0.0, 0.0, 0.0, hover]]))
    assert not bool(info.too_close[0])


@pytest.mark.integration
def test_so_rpy_env_keeps_12_mpc_states() -> None:
    from lsy_drone_racing.control.ac_mpc.env import TrainEnv
    from lsy_drone_racing.utils import load_config

    env = TrainEnv(load_config(CONFIG), 1, 0, "cpu")
    _, states = env.observe(env.reset())
    assert states.shape == (1, 12)
