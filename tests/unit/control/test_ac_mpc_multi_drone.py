"""Tests of the AC-MPC training with several drones per world."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.spatial.transform import Rotation as R

from lsy_drone_racing.control.ac_mpc.env import (
    TAKEOFF_STEPS,
    TrainEnv,
    hover_rotor_speed,
    race_settings,
    start_before_gate,
    true_gates_obs,
)
from lsy_drone_racing.control.ac_mpc.model import hover_thrust, load_model_params
from lsy_drone_racing.control.ac_mpc.observation import N_OBS, gate_pose, pass_frame
from lsy_drone_racing.control.ac_mpc.opponents import (
    ControllerOpponent,
    JaxOpponent,
    policy_opponent,
)
from lsy_drone_racing.control.ac_mpc.ppo import RunningStats, approx_kl, weighted_mean
from lsy_drone_racing.envs.race_core import obs
from lsy_drone_racing.utils import load_config

if TYPE_CHECKING:
    from lsy_drone_racing.control.ac_mpc.env import EnvState

CONFIG_DIR = Path(__file__).parents[3] / "config"
POLICY_DIR = Path(__file__).parents[3] / "lsy_drone_racing/control/assets/ac_mpc"
DRONE = "cf21B_500"
N_ENVS = 2

# region Pure functions


@pytest.mark.unit
def test_weighted_mean_ignores_zero_weights() -> None:
    x = jnp.array([[1.0, 2.0], [3.0, 4.0], [100.0, -100.0]])
    weight = jnp.array([1.0, 1.0, 0.0])
    np.testing.assert_allclose(weighted_mean(x, weight[:, None], axis=0), [2.0, 3.0])
    assert weighted_mean(x, jnp.ones((3, 1))) == x.mean()
    assert weighted_mean(x, jnp.zeros((3, 1))) == 0.0


@pytest.mark.unit
def test_running_stats_count_only_weighted_rows() -> None:
    rng = np.random.default_rng(5)
    data = rng.normal(2.0, 3.0, (300, 4))
    weight = rng.random(300) < 0.7
    stats = RunningStats.create(4)
    for chunk, w in zip(np.split(data, 3), np.split(weight, 3)):
        stats = stats.update(jnp.asarray(chunk), jnp.asarray(w, dtype=jnp.float32))
    np.testing.assert_allclose(stats.mean, data[weight].mean(0), rtol=1e-4)
    np.testing.assert_allclose(stats.var, data[weight].var(0), rtol=1e-3)


@pytest.mark.unit
def test_approx_kl_ignores_zero_weights() -> None:
    log_prob = jnp.array([0.0, 0.0, 5.0])
    old = jnp.zeros(3)
    assert approx_kl(log_prob, old, jnp.array([1.0, 1.0, 0.0])) == 0.0
    assert approx_kl(log_prob, old, jnp.ones(3)) == approx_kl(log_prob, old)


@pytest.mark.unit
def test_race_settings_of_single_and_multi_drone_configs() -> None:
    single = load_config(CONFIG_DIR / "real_track.toml")
    multi = load_config(CONFIG_DIR / "multi_real_track.toml")
    assert race_settings(single) == (50, 0.7, "attitude")
    assert race_settings(multi) == (50, 0.7, "attitude")
    mixed = copy.deepcopy(multi)
    mixed.env.kwargs[1]["freq"] = 100
    with pytest.raises(ValueError, match="same freq"):
        race_settings(mixed)


@pytest.mark.unit
def test_lateral_shift_moves_the_start_along_the_gate() -> None:
    gate = jnp.array([0.5, 0.2, 1.0])
    rot = pass_frame(jnp.asarray(R.from_euler("z", 0.8).as_quat()), 1.0)
    low, high = jnp.array([-2.3, -1.55]), jnp.array([2.3, 1.55])
    key = jax.random.key(3)
    pos, vel = start_before_gate(key, gate, rot, low, high)
    shifted_pos, shifted_vel = start_before_gate(key, gate, rot, low, high, 0.3)
    np.testing.assert_allclose(shifted_pos - pos, 0.3 * rot[:, 1], atol=1e-6)
    np.testing.assert_allclose(shifted_vel, vel)


# region Env with two drones


def two_drone_env(track_start_prob: float) -> TrainEnv:
    config = load_config(CONFIG_DIR / "multi_real_track.toml")
    return TrainEnv(config, N_ENVS, seed=0, device="cpu", track_start_prob=track_start_prob)


@pytest.fixture(scope="module")
def env_from_start() -> TrainEnv:
    return two_drone_env(track_start_prob=1.0)


@pytest.mark.integration
def test_every_drone_is_an_agent(env_from_start: TrainEnv) -> None:
    env = env_from_start
    state = env.reset()
    obs, mpc_state = env.observe(state)
    assert env.n_drones == 2
    assert env.n_agents == 2 * N_ENVS
    assert obs.shape == (env.n_agents, N_OBS)
    assert mpc_state.shape == (env.n_agents, 12)
    assert state.racing.shape == (env.n_agents,)
    assert state.racing.all()
    # World-major rows: agent 1 is drone 1 of world 0
    np.testing.assert_allclose(mpc_state[1, 6:9], state.data.sim_data.states.vel[0, 1])


@pytest.mark.integration
def test_mid_track_starts_put_the_drones_side_by_side() -> None:
    env = two_drone_env(track_start_prob=0.0)
    state = env.reset()
    agents = true_gates_obs(state.data)
    pos = state.data.sim_data.states.pos
    vel = state.data.sim_data.states.vel
    for world in range(N_ENVS):
        first, second = 2 * world, 2 * world + 1
        n_passed = agents["n_gates_passed"]
        assert n_passed[first] == n_passed[second] >= 1
        own = jax.tree.map(lambda v: v[first], agents)
        _, rot = gate_pose(own, n_passed[first])
        np.testing.assert_allclose(pos[world, 1] - pos[world, 0], 0.4 * rot[:, 1], atol=1e-5)
        np.testing.assert_allclose(vel[world, 1], vel[world, 0], atol=1e-6)


def lift_second_drone(state: EnvState) -> EnvState:
    """Put drone 1 of every world level and at rest 1 m above its start, with hovering rotors."""
    data = state.data
    states = data.sim_data.states
    pos = states.pos.at[:, 1, 2].set(1.0)
    states = states.replace(
        pos=pos,
        quat=states.quat.at[:, 1].set(jnp.array([0.0, 0.0, 0.0, 1.0])),
        vel=states.vel.at[:, 1].set(0.0),
        ang_vel=states.ang_vel.at[:, 1].set(0.0),
        rotor_vel=states.rotor_vel.at[:, 1].set(hover_rotor_speed(DRONE)),
    )
    data = data.replace(
        sim_data=data.sim_data.replace(states=states), last_drone_pos=pos, takeoff_pos=pos
    )
    return state._replace(data=data)


@pytest.mark.integration
def test_an_ended_drone_leaves_the_race_while_the_other_flies_on(env_from_start: TrainEnv) -> None:
    """Drone 0 stays on the ground (no thrust) and ends as idle or crashed; drone 1 hovers."""
    env = env_from_start
    step = jax.jit(env.step)
    state = lift_second_drone(env.reset())
    thrust = hover_thrust(load_model_params(DRONE))
    action = jnp.zeros((env.n_agents, 4)).at[1::2, 3].set(thrust)
    first_drones, second_drones = np.arange(0, env.n_agents, 2), np.arange(1, env.n_agents, 2)
    for _ in range(TAKEOFF_STEPS):
        state, reward, info = step(state, action)
        assert not info.done[second_drones].any()
    assert not state.racing[first_drones].any()
    assert state.racing[second_drones].all()
    assert (state.data.steps == TAKEOFF_STEPS).all()  # No world was reset

    state, reward, info = step(state, action)
    np.testing.assert_array_equal(reward[first_drones], 0.0)
    assert not info.done[first_drones].any()
    np.testing.assert_allclose(state.data.sim_data.states.pos[:, 0], -1.0)  # Out of the way
    assert (state.data.steps == TAKEOFF_STEPS + 1).all()


@pytest.mark.integration
def test_a_world_without_racing_drones_resets(env_from_start: TrainEnv) -> None:
    env = env_from_start
    state = env.reset()
    state, _, _ = env.step(state, jnp.zeros((env.n_agents, 4)))
    racing = state.racing.at[0:2].set(False)  # Both drones of world 0 are out
    state, reward, _ = env.step(state._replace(racing=racing), jnp.zeros((env.n_agents, 4)))
    assert state.racing.all()
    np.testing.assert_array_equal(reward[0:2], 0.0)
    assert state.data.steps[0] == 0
    assert state.data.steps[1] == 2


# region Opponents


@pytest.mark.unit
def test_jax_opponent_flies_each_of_its_drones() -> None:
    def policy(world_obs: dict[str, jnp.ndarray], rank: int) -> jnp.ndarray:
        return jnp.concatenate((world_obs["pos"][rank], jnp.array([rank])))

    pos = jnp.arange(2 * 3 * 3, dtype=jnp.float32).reshape(2, 3, 3)  # 2 worlds, 3 drones
    actions = JaxOpponent((2, 0), policy).actions({"pos": pos}, None, None)
    assert actions.shape == (2, 2, 4)
    np.testing.assert_array_equal(actions[1, 0], [*pos[1, 2], 2])
    np.testing.assert_array_equal(actions[0, 1], [*pos[0, 0], 0])


@pytest.mark.unit
def test_opponent_drones_must_exist_and_leave_one_to_train() -> None:
    config = load_config(CONFIG_DIR / "multi_real_track.toml")
    with pytest.raises(ValueError, match="Opponent drones"):
        TrainEnv(config, N_ENVS, 0, "cpu", opponent=JaxOpponent((2,), None))
    with pytest.raises(ValueError, match="none is left"):
        TrainEnv(config, N_ENVS, 0, "cpu", opponent=JaxOpponent((0, 1), None))


def climbing_opponent() -> JaxOpponent:
    """Drone 1 holds its attitude level and climbs slowly."""
    thrust = 1.2 * hover_thrust(load_model_params(DRONE))
    return JaxOpponent((1,), lambda world_obs, rank: jnp.array([0.0, 0.0, 0.0, thrust]))


@pytest.mark.integration
def test_only_the_trained_drones_are_agents() -> None:
    config = load_config(CONFIG_DIR / "multi_real_track.toml")
    env = TrainEnv(config, N_ENVS, 0, "cpu", track_start_prob=1.0, opponent=climbing_opponent())
    step = jax.jit(env.step)
    state = env.reset()
    assert state.new_episode.all()
    obs_, _ = env.observe(state)
    assert env.n_agents == N_ENVS
    assert obs_.shape == (N_ENVS, N_OBS)
    action = jnp.zeros((env.n_agents, 4))  # The trained drone 0 stays on the ground
    for _ in range(TAKEOFF_STEPS - 1):
        state, reward, info = step(state, action)
        assert reward.shape == info.done.shape == (N_ENVS,)
        assert not state.new_episode.any()
    pos = state.data.sim_data.states.pos
    assert (pos[:, 1, 2] > 0.1).all()  # The opponent took off
    assert (pos[:, 0, 2] < 0.1).all()
    # Drone 0 ends as idle (or crashed); its world resets although the opponent still flies
    state, _, info = step(state, action)
    assert info.done.all()
    assert state.new_episode.all()
    assert (state.data.steps == 0).all()


@pytest.mark.integration
def test_controller_and_jax_opponents_agree_on_the_same_policy() -> None:
    """`attitude_ac_mpc_multi.py` run in Python flies like the same policy compiled into JAX."""
    config = load_config(CONFIG_DIR / "multi_real_track.toml")
    env = TrainEnv(config, N_ENVS, 0, "cpu", track_start_prob=0.0)
    state = env.reset()
    controller = ControllerOpponent("attitude_ac_mpc_multi.py", (1,), config, N_ENVS)
    jax_policy = policy_opponent(POLICY_DIR, (1,))
    racing = state.racing.reshape(N_ENVS, 2)
    world_obs = obs(state.data)
    from_controller = controller.actions(world_obs, state.new_episode, racing)
    np.testing.assert_allclose(
        from_controller, jax_policy.actions(world_obs, state.new_episode, racing), atol=1e-5
    )
    first = controller._instances[0][1]
    # A later step of the same episode keeps the instances, a new episode builds new ones
    controller.actions(world_obs, jnp.zeros(N_ENVS, dtype=bool), racing)
    assert controller._instances[0][1] is first
    controller.actions(world_obs, jnp.ones(N_ENVS, dtype=bool), racing)
    assert controller._instances[0][1] is not first


@pytest.mark.integration
def test_controller_opponent_flies_inside_the_compiled_step() -> None:
    config = load_config(CONFIG_DIR / "multi_real_track.toml")
    opponent = ControllerOpponent("attitude_ac_mpc_multi.py", (1,), config, N_ENVS)
    env = TrainEnv(config, N_ENVS, 0, "cpu", track_start_prob=1.0, opponent=opponent)
    rollout = jax.jit(
        lambda state: jax.lax.scan(
            lambda s, _: (env.step(s, jnp.zeros((env.n_agents, 4)))[0], None), state, None, 30
        )[0]
    )
    state = rollout(env.reset())
    assert (state.data.sim_data.states.pos[:, 1, 2] > 0.1).all()  # The policy took off
