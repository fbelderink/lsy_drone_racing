"""Tests of the recurrent AC-MPC policy with an opponent LSTM and its training."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from crazyflow.sim.data import SimState
from scipy.spatial.transform import Rotation as R

from lsy_drone_racing.control.ac_mpc import checkpoint
from lsy_drone_racing.control.ac_mpc.env import (
    FIXED_OPPONENT,
    HOVER,
    RECURRENT_OPPONENT,
    SELF_PLAY,
    TAKEOFF_STEPS,
    THRUST_SCALE_RANGE,
    TrainEnv,
    other_drone,
    swap_drones,
)
from lsy_drone_racing.control.ac_mpc.hover import (
    MIN_DISTANCE,
    MIN_HEIGHT,
    hover_action,
    hover_point,
)
from lsy_drone_racing.control.ac_mpc.model import (
    denormalize_action,
    hover_thrust,
    load_model_params,
)
from lsy_drone_racing.control.ac_mpc.networks import (
    LSTM_WIDTH,
    Critic,
    OpponentLSTM,
    RecurrentArch,
    RecurrentCritic,
    build_actor,
    build_recurrent_actor,
    zero_carry,
)
from lsy_drone_racing.control.ac_mpc.observation import N_OBS, pass_frame
from lsy_drone_racing.control.ac_mpc.opponent_obs import N_OPP_OBS, opponent_input, opponent_out
from lsy_drone_racing.control.ac_mpc.opponents import policy_opponent, recurrent_opponent
from lsy_drone_racing.control.ac_mpc.ppo import OBS_CLIP, PPOConfig, schedule_at
from lsy_drone_racing.control.ac_mpc.ppo_recurrent import RecurrentPPO, Sequences, reset_carry
from lsy_drone_racing.control.ac_mpc.reward import (
    AHEAD_REWARD,
    OPPONENT_CRASH_REWARD,
    RACE_CRASH_REWARD,
    Events,
    RewardConfig,
    race_bonus,
    step_reward,
)
from lsy_drone_racing.control.ac_mpc.warm_start import (
    pass_through,
    recurrent_param_groups,
    recurrent_params_from,
)
from lsy_drone_racing.envs.race_core import obs
from lsy_drone_racing.utils import load_config

if TYPE_CHECKING:
    from lsy_drone_racing.control.ac_mpc.model import ModelParams
    from lsy_drone_racing.control.ac_mpc.opponents import JaxOpponent

REPO = Path(__file__).parents[3]
CONFIG_DIR = REPO / "config"
POLICY_DIR = REPO / "lsy_drone_racing/control/assets/ac_mpc"
LSTM_POLICY_DIR = REPO / "lsy_drone_racing/control/assets/ac_mpc_lstm"
DRONE = "cf21B_500"
DT = 0.02
HORIZON = 2
N_ENVS = 2
WIDE = RecurrentArch(lstm_width=32, own_width=64)


@pytest.fixture(scope="module")
def model() -> ModelParams:
    return load_model_params(DRONE)


def recurrent_params(
    model: ModelParams, key: jax.Array, arch: RecurrentArch = RecurrentArch()
) -> dict:
    """Fresh recurrent parameters, as `RecurrentPPO.init` builds them."""
    actor, _ = build_recurrent_actor(HORIZON, model, DT, arch.own_width)
    keys = jax.random.split(key, 3)
    obs_, h = jnp.zeros(N_OBS), jnp.zeros(arch.lstm_width)
    lstm = OpponentLSTM(arch.lstm_width)
    return {
        "actor": actor.init(keys[0], obs_, h),
        "critic": RecurrentCritic(arch.own_width).init(keys[1], obs_, h),
        "lstm": lstm.init(keys[2], zero_carry(width=arch.lstm_width), jnp.zeros(N_OPP_OBS)),
        "log_std": jnp.zeros(4),
    }


def drone_state(pos: list[float], vel: list[float], rpy: list[float]) -> dict[str, jnp.ndarray]:
    return {
        "pos": jnp.asarray(pos, dtype=jnp.float32),
        "vel": jnp.asarray(vel, dtype=jnp.float32),
        "quat": jnp.asarray(R.from_euler("xyz", rpy).as_quat(), dtype=jnp.float32),
        "ang_vel": jnp.array([0.1, -0.2, 0.3]),
    }


# region Opponent input


@pytest.mark.unit
def test_opponent_input_layout() -> None:
    own = drone_state([1.0, 2.0, 1.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
    opp = drone_state([1.5, 1.0, 1.2], [1.0, -1.0, 0.5], [0.1, 0.2, 0.3])
    x = opponent_input(own, opp)
    assert x.shape == (N_OPP_OBS,)
    np.testing.assert_allclose(x[:3], [0.5, -1.0, 0.2], atol=1e-6)
    np.testing.assert_allclose(x[3:6], [1.0, -1.0, 0.5])
    rot = R.from_euler("xyz", [0.1, 0.2, 0.3]).as_matrix()
    np.testing.assert_allclose(x[6:15], rot.reshape(-1), atol=1e-6)
    np.testing.assert_allclose(x[15:], [0.1, -0.2, 0.3])


@pytest.mark.unit
@pytest.mark.parametrize(
    ("airborne", "height", "gates", "out"),
    [
        (False, 0.0, 0, False),  # Still on its start pad
        (True, 1.0, 3, False),  # Racing
        (True, 0.02, 3, True),  # Fell onto the floor
        (False, -1.0, 0, True),  # Disabled in the simulator before taking off
        (True, 1.0, 4, True),  # Finished
    ],
)
def test_opponent_out(airborne: bool, height: float, gates: int, out: bool) -> None:
    assert bool(opponent_out(airborne, height, gates, 4)) == out


# region Networks


@pytest.mark.unit
def test_without_opponent_the_taken_over_policy_is_unchanged(model: ModelParams) -> None:
    saved, _ = checkpoint.load(POLICY_DIR)
    params = recurrent_params_from(saved["params"], recurrent_params(model, jax.random.key(0)))
    _, mean = build_recurrent_actor(HORIZON, model, DT)
    _, old_mean = build_actor("mpc", HORIZON, model, DT)
    rng = np.random.default_rng(0)
    obs_ = jnp.asarray(rng.normal(size=N_OBS), dtype=jnp.float32)
    x0 = jnp.asarray(rng.normal(scale=0.3, size=12), dtype=jnp.float32)
    zero_h = jnp.zeros(LSTM_WIDTH)
    np.testing.assert_allclose(
        mean(params["actor"], obs_, zero_h, x0), old_mean(saved["params"]["actor"], obs_, x0)
    )
    np.testing.assert_allclose(
        RecurrentCritic().apply(params["critic"], obs_, zero_h),
        Critic().apply(saved["params"]["critic"], obs_),
        rtol=1e-6,
    )
    np.testing.assert_array_equal(params["log_std"], saved["params"]["log_std"])
    # The new layers start random, so an opponent changes the policy from the start
    h = jnp.full(LSTM_WIDTH, 0.5)
    assert not np.allclose(
        mean(params["actor"], obs_, h, x0), mean(params["actor"], obs_, zero_h, x0)
    )


@pytest.mark.unit
def test_own_layer_starts_as_an_exact_copy_of_the_taken_over_policy(model: ModelParams) -> None:
    saved, _ = checkpoint.load(POLICY_DIR)
    params = recurrent_params_from(
        saved["params"], recurrent_params(model, jax.random.key(0), WIDE)
    )
    _, mean = build_recurrent_actor(HORIZON, model, DT, WIDE.own_width)
    _, old_mean = build_actor("mpc", HORIZON, model, DT)
    rng = np.random.default_rng(1)
    zero_h = jnp.zeros(WIDE.lstm_width)
    # Includes observations at the clip bounds, where the pass-through is tightest
    for obs_ in (
        jnp.asarray(rng.normal(size=N_OBS), dtype=jnp.float32),
        jnp.full(N_OBS, -OBS_CLIP),
        jnp.full(N_OBS, OBS_CLIP),
    ):
        x0 = jnp.asarray(rng.normal(scale=0.3, size=12), dtype=jnp.float32)
        np.testing.assert_allclose(
            mean(params["actor"], obs_, zero_h, x0),
            old_mean(saved["params"]["actor"], obs_, x0),
            rtol=1e-4,
            atol=1e-5,
        )
        np.testing.assert_allclose(
            RecurrentCritic(WIDE.own_width).apply(params["critic"], obs_, zero_h),
            Critic().apply(saved["params"]["critic"], obs_),
            rtol=1e-4,
            atol=1e-4,
        )
    # The own layer's extra units start random, but without effect
    own = params["actor"]["params"]["own"]
    assert own["kernel"].shape == (N_OBS, WIDE.own_width)
    assert np.any(own["kernel"][:, N_OBS:] != 0)
    np.testing.assert_array_equal(
        params["actor"]["params"]["MLP_0"]["Dense_0"]["kernel"][N_OBS:], 0
    )


@pytest.mark.unit
def test_pass_through_needs_room_for_the_observation() -> None:
    own = {"kernel": jnp.zeros((N_OBS, N_OBS - 1)), "bias": jnp.zeros(N_OBS - 1)}
    first = {"kernel": jnp.zeros((N_OBS, 8)), "bias": jnp.zeros(8)}
    with pytest.raises(ValueError, match="cannot pass"):
        pass_through(own, first)


@pytest.mark.unit
def test_arch_from_meta_defaults_to_the_first_lstm_policy() -> None:
    assert RecurrentArch.from_meta({}) == RecurrentArch(LSTM_WIDTH, 0)
    assert RecurrentArch.from_meta(WIDE.to_meta()) == WIDE
    _, meta = checkpoint.load(LSTM_POLICY_DIR)
    assert RecurrentArch.from_meta(meta) == RecurrentArch(16, 0)


@pytest.mark.unit
def test_reset_carry_zeroes_only_new_episodes() -> None:
    carry = (jnp.ones((3, LSTM_WIDTH)), 2 * jnp.ones((3, LSTM_WIDTH)))
    c, h = reset_carry(carry, jnp.array([False, True, False]))
    np.testing.assert_array_equal(c[1], 0.0)
    np.testing.assert_array_equal(h[1], 0.0)
    np.testing.assert_array_equal(c[jnp.array([0, 2])], 1.0)
    np.testing.assert_array_equal(h[jnp.array([0, 2])], 2.0)
    assert all(np.all(x == 0) for x in zero_carry((5,)))


@pytest.mark.unit
def test_param_groups_keep_only_the_taken_over_parameters(model: ModelParams) -> None:
    params = recurrent_params(model, jax.random.key(1), WIDE)
    is_actor, is_kept = recurrent_param_groups(params)
    assert all(v == 0.0 for v in jax.tree.leaves(is_actor))
    for net in ("actor", "critic"):
        assert all(v == 1.0 for v in jax.tree.leaves(is_kept[net]["params"]["MLP_0"]))
        assert all(v == 0.0 for v in jax.tree.leaves(is_kept[net]["params"]["opponent"]))
        assert all(v == 0.0 for v in jax.tree.leaves(is_kept[net]["params"]["own"]))
    assert all(v == 0.0 for v in jax.tree.leaves(is_kept["lstm"]))
    np.testing.assert_array_equal(is_kept["log_std"], 1.0)


# region Race rewards


@pytest.mark.unit
def test_race_rewards_double_the_crash_penalty() -> None:
    no, yes = jnp.asarray(False), jnp.asarray(True)
    pos, ang_vel, zero = jnp.zeros(3), jnp.zeros(3), jnp.asarray(0)
    config = RewardConfig.race()
    assert config.crash == RACE_CRASH_REWARD == 2 * RewardConfig().crash
    for events in (Events(no, no, yes, no, no), Events(no, no, no, no, yes)):  # Crash, idle
        assert step_reward(pos, pos, pos, ang_vel, zero, events, config.crash) == RACE_CRASH_REWARD


@pytest.mark.unit
@pytest.mark.parametrize(
    ("gates", "passed", "survived", "opp_gates", "opp_racing", "opp_crashed", "bonus"),
    [
        (3, True, True, 2, True, False, AHEAD_REWARD),  # First through gate 3
        (3, True, True, 3, True, False, 0.0),  # The other drone passed it before or with it
        (3, True, True, 2, False, False, 0.0),  # The other drone is out: no bonus for gates
        (3, True, False, 2, True, False, 0.0),  # Passed, but crashed in the same step
        (3, False, True, 2, False, True, OPPONENT_CRASH_REWARD),  # Outlasted the other drone
        (3, False, False, 2, False, True, 0.0),  # Collision: both out
        (3, True, True, 2, False, True, OPPONENT_CRASH_REWARD),  # Crash bonus, not ahead
    ],
)
def test_race_bonus(
    gates: int,
    passed: bool,
    survived: bool,
    opp_gates: int,
    opp_racing: bool,
    opp_crashed: bool,
    bonus: float,
) -> None:
    args = (gates, passed, survived, opp_gates, opp_racing, opp_crashed)
    args = tuple(jnp.asarray(a) for a in args)
    assert race_bonus(*args, RewardConfig.race()) == bonus
    assert race_bonus(*args, RewardConfig()) == 0.0


# region Swaps and thrust factors


@pytest.mark.unit
def test_swap_drones_swaps_only_the_given_worlds() -> None:
    states = SimState.create(3, 2, jax.devices("cpu")[0])
    pos = jnp.arange(18, dtype=jnp.float32).reshape(3, 2, 3)
    states = states.replace(pos=pos, rotor_vel=jnp.arange(24.0).reshape(3, 2, 4))
    swap = jnp.array([True, False, True])
    swapped, last = swap_drones(states, pos, swap)
    for world in range(3):
        expected = pos[world, ::-1] if swap[world] else pos[world]
        np.testing.assert_array_equal(swapped.pos[world], expected)
        np.testing.assert_array_equal(last[world], expected)
    np.testing.assert_array_equal(swapped.rotor_vel[0], states.rotor_vel[0, ::-1])


@pytest.mark.unit
def test_other_drone_flips_within_worlds() -> None:
    np.testing.assert_array_equal(other_drone(jnp.arange(6)), [1, 0, 3, 2, 5, 4])


@pytest.mark.integration
def test_thrust_factors_drain_one_drone_by_role() -> None:
    env = mixed_env((1.0, 0.0, 0.0, 0.0), thrust_scale_prob=0.5)
    n = 4000
    kind = jnp.asarray(np.arange(n) % 4)
    scale = env._thrust_scales(jax.random.key(0), kind)
    assert scale.shape == (n, 2)
    drained = scale < 1.0
    assert not drained.all(axis=1).any()  # At most one drone per world
    assert not drained[kind == HOVER].any()
    for role in (FIXED_OPPONENT, RECURRENT_OPPONENT):
        assert not drained[kind == role, 0].any()
        assert abs(float(drained[kind == role, 1].mean()) - 0.5) < 0.05
    self_play = drained[kind == SELF_PLAY]
    assert abs(float(self_play.any(axis=1).mean()) - 0.5) < 0.05
    assert abs(float(self_play[:, 0].mean()) - 0.25) < 0.05  # Either drone
    low, high = THRUST_SCALE_RANGE
    assert scale[drained].min() >= low
    assert scale[drained].max() < high


@pytest.mark.unit
def test_thrust_scaling_and_swaps_need_their_drones() -> None:
    config = load_config(CONFIG_DIR / "multi_real_track.toml")
    single = load_config(CONFIG_DIR / "real_track.toml")
    with pytest.raises(ValueError, match="Start swaps"):
        TrainEnv(single, N_ENVS, 0, "cpu", swap_prob=0.5)
    with pytest.raises(ValueError, match="Thrust scaling"):
        TrainEnv(config, N_ENVS, 0, "cpu", thrust_scale_prob=0.5)


# region Hover opponent


@pytest.mark.unit
def test_hover_point_lies_between_start_and_gate() -> None:
    start = jnp.array([-1.0, 0.0, 0.0])
    gate = jnp.array([1.5, 0.5, 1.0])
    rot = pass_frame(jnp.asarray(R.from_euler("z", 0.3).as_quat()), 1.0)
    low, high = jnp.array([-3.0, -3.0, 0.0]), jnp.array([3.0, 3.0, 2.5])
    keys = jax.random.split(jax.random.key(0), 500)
    points = jax.vmap(hover_point, in_axes=(0, None, None, None, None, None))(
        keys, start, gate, rot, low, high
    )
    assert np.all(np.linalg.norm(points - start, axis=1) >= MIN_DISTANCE - 1e-5)
    assert np.all((points - gate) @ rot[:, 0] <= -MIN_DISTANCE + 1e-5)
    assert np.all(points[:, 2] >= MIN_HEIGHT)
    # On average on the middle part of the line
    fraction = (points - start) @ (gate - start) / jnp.sum((gate - start) ** 2)
    assert 0.4 < float(fraction.mean()) < 0.6


@pytest.mark.unit
def test_hover_point_stays_inside_the_limits() -> None:
    start, gate = jnp.array([0.0, 0.0, 1.0]), jnp.array([2.4, 0.0, 1.0])
    rot = pass_frame(jnp.array([0.0, 0.0, 0.0, 1.0]), 1.0)
    low, high = jnp.array([-1.0, -1.0, 0.0]), jnp.array([1.0, 1.0, 2.0])
    keys = jax.random.split(jax.random.key(1), 200)
    points = jax.vmap(hover_point, in_axes=(0, None, None, None, None, None))(
        keys, start, gate, rot, low, high
    )
    assert np.all(points[:, :2] <= 0.8 + 1e-6)
    assert np.all(points[:, :2] >= -0.8 - 1e-6)


@pytest.mark.unit
def test_hover_action_holds_and_pulls_towards_the_target(model: ModelParams) -> None:
    at_rest = drone_state([0.0, 0.0, 1.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
    action = hover_action(at_rest, jnp.array([0.0, 0.0, 1.0]), model)
    np.testing.assert_allclose(action, [0.0, 0.0, 0.0, hover_thrust(model)], atol=1e-6)
    action = hover_action(at_rest, jnp.array([0.2, 0.1, 1.0]), model)
    assert action[1] > 0  # Pitch tilts the thrust towards +x
    assert action[0] < 0  # Roll tilts it towards +y
    action = hover_action(at_rest, jnp.array([0.0, 0.0, 1.2]), model)
    assert action[3] > hover_thrust(model)


# region Env with an opponent mix


def mixed_env(
    mix: tuple[float, float, float, float],
    track_start_prob: float = 1.0,
    opponent: JaxOpponent | None = None,
    **kwargs: Any,
) -> TrainEnv:
    config = load_config(CONFIG_DIR / "multi_real_track.toml")
    return TrainEnv(
        config,
        N_ENVS,
        0,
        "cpu",
        track_start_prob=track_start_prob,
        opponent=opponent,
        opponent_mix=mix,
        **kwargs,
    )


@pytest.mark.unit
def test_opponent_mix_must_fit() -> None:
    config = load_config(CONFIG_DIR / "multi_real_track.toml")
    single = load_config(CONFIG_DIR / "real_track.toml")
    with pytest.raises(ValueError, match="two drones"):
        TrainEnv(single, N_ENVS, 0, "cpu", opponent_mix=(0.0, 0.0, 1.0, 0.0))
    with pytest.raises(ValueError, match="summing to 1"):
        TrainEnv(config, N_ENVS, 0, "cpu", opponent_mix=(0.5, 0.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="four non-negative"):
        TrainEnv(config, N_ENVS, 0, "cpu", opponent_mix=(0.0, 0.0, 1.0))
    with pytest.raises(ValueError, match="but no opponent"):
        TrainEnv(config, N_ENVS, 0, "cpu", opponent_mix=(0.5, 0.5, 0.0, 0.0))
    with pytest.raises(ValueError, match="no such opponent"):
        TrainEnv(config, N_ENVS, 0, "cpu", opponent_mix=(0.5, 0.0, 0.0, 0.5))


@pytest.mark.integration
@pytest.mark.parametrize("track_start_prob", [1.0, 0.0])
def test_hovering_opponent_holds_its_point_and_only_drone_0_trains(track_start_prob: float) -> None:
    env = mixed_env((0.0, 0.0, 1.0, 0.0), track_start_prob)
    step = jax.jit(env.step)
    state = env.reset()
    assert (state.opponent_kind == HOVER).all()
    pos = state.data.sim_data.states.pos
    np.testing.assert_allclose(pos[:, 1], state.hover_target, atol=1e-6)
    assert env.n_agents == 2 * N_ENVS
    np.testing.assert_array_equal(env.active(state), [True, False] * N_ENVS)
    opp_obs, opp_racing, new_episode = env.observe_opponents(state)
    assert opp_obs.shape == (env.n_agents, N_OPP_OBS)
    np.testing.assert_allclose(opp_obs[0, :3], pos[0, 1] - pos[0, 0], atol=1e-6)
    np.testing.assert_allclose(opp_obs[1, :3], pos[0, 0] - pos[0, 1], atol=1e-6)
    assert opp_racing.all()
    assert new_episode.all()
    # Drone 0 hovers in place with the hover command; drone 1's own actions are ignored
    thrust = hover_thrust(load_model_params(DRONE))
    action = jnp.zeros((env.n_agents, 4)).at[0::2, 3].set(thrust)
    for _ in range(TAKEOFF_STEPS + 10):
        state, _, info = step(state, action)
        assert not info.done[1::2].any()  # Drone 1 is never counted
    racing = state.racing.reshape(N_ENVS, 2)
    assert racing[:, 1].all()  # The hovering drone is not idle and has not crashed
    hover_pos = state.data.sim_data.states.pos[:, 1]
    assert np.all(np.linalg.norm(hover_pos - state.hover_target, axis=1) < 0.1)


@pytest.mark.integration
def test_fixed_opponent_flies_drone_1_in_its_worlds() -> None:
    opponent = policy_opponent(POLICY_DIR, (1,))
    env = mixed_env((0.0, 1.0, 0.0, 0.0), 0.0, opponent=opponent)
    state = env.reset()
    world_obs = obs(state.data)
    expected = opponent.actions(world_obs, state.new_episode, None)[:, 0]
    actions, _ = env._mixed_actions(state, jnp.zeros((N_ENVS, 2, 4)))
    np.testing.assert_allclose(actions[:, 1], expected, atol=1e-6)


@pytest.mark.integration
def test_self_play_makes_both_drones_agents() -> None:
    env = mixed_env((1.0, 0.0, 0.0, 0.0))
    state = env.reset()
    assert (state.opponent_kind == SELF_PLAY).all()
    assert env.active(state).all()
    action = jnp.arange(env.n_agents * 4, dtype=jnp.float32).reshape(N_ENVS, 2, 4)
    actions, _ = env._mixed_actions(state, action)
    np.testing.assert_array_equal(actions, action)


@pytest.mark.integration
def test_recurrent_opponent_flies_drone_1_and_restarts_its_lstm() -> None:
    opponent = recurrent_opponent(LSTM_POLICY_DIR)
    assert opponent.width == LSTM_WIDTH
    env = mixed_env((0.0, 0.0, 0.0, 1.0), 0.0, recurrent_opponent=opponent)
    state = env.reset()
    assert (state.opponent_kind == RECURRENT_OPPONENT).all()
    np.testing.assert_array_equal(env.active(state), [True, False] * N_ENVS)
    act, carry, _ = checkpoint.load_recurrent_policy(LSTM_POLICY_DIR)
    world_obs = obs(state.data)
    expected, expected_carry = act(
        jax.tree.map(lambda v: v[0, 1], world_obs),
        jax.tree.map(lambda v: v[0, 0], world_obs),
        True,
        carry,
    )
    # A stale LSTM state of an old episode is dropped at the new episode's start
    stale = jax.tree.map(lambda x: jnp.ones((N_ENVS, x.shape[-1])), carry)
    actions, new_carry = env._mixed_actions(
        state._replace(opponent_carry=stale), jnp.zeros((2, 2, 4))
    )
    np.testing.assert_allclose(actions[0, 1], expected, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(new_carry[1][0], expected_carry[1], rtol=1e-5, atol=1e-5)
    # Within the episode, the LSTM state carries over
    ongoing = state._replace(opponent_carry=stale, new_episode=jnp.zeros(N_ENVS, dtype=bool))
    actions, _ = env._mixed_actions(ongoing, jnp.zeros((2, 2, 4)))
    assert not np.allclose(actions[0, 1], expected, atol=1e-5)
    # Stepping the env keeps the opponent's LSTM state
    state, _, _ = jax.jit(env.step)(state, jnp.zeros((env.n_agents, 4)))
    assert not np.array_equal(state.opponent_carry[1], 0.0)


@pytest.mark.integration
def test_start_swap_exchanges_the_start_positions() -> None:
    plain = mixed_env((1.0, 0.0, 0.0, 0.0)).reset()
    swapped = mixed_env((1.0, 0.0, 0.0, 0.0), swap_prob=1.0).reset()
    pos = plain.data.sim_data.states.pos
    np.testing.assert_allclose(swapped.data.sim_data.states.pos, pos[:, ::-1], atol=1e-6)
    np.testing.assert_allclose(swapped.data.last_drone_pos, plain.data.last_drone_pos[:, ::-1])


@pytest.mark.integration
def test_thrust_factor_scales_the_thrust_command(model: ModelParams) -> None:
    env = mixed_env((1.0, 0.0, 0.0, 0.0))
    sent = {}
    core_step = env.core._step

    def spy(data: Any, actions: jax.Array) -> Any:
        sent["actions"] = actions
        return core_step(data, actions)

    env.core._step = spy
    state = env.reset()
    state = state._replace(thrust_scale=jnp.array([[1.0, 0.9], [0.8, 1.0]]))
    action = jnp.ones((env.n_agents, 4)).at[:, 3].set(hover_thrust(model))
    env.step(state, action)
    thrust = hover_thrust(model) * np.array([[1.0, 0.9], [0.8, 1.0]])
    np.testing.assert_allclose(sent["actions"][..., 3], thrust, rtol=1e-6)
    np.testing.assert_array_equal(sent["actions"][..., :3], 1.0)


@pytest.mark.integration
def test_race_outcome_rewards_beating_the_other_drone() -> None:
    env = mixed_env((1.0, 0.0, 0.0, 0.0), rewards=RewardConfig.race())
    state = env.reset()  # Two worlds, both self-play
    no = jnp.zeros(2 * N_ENVS, dtype=bool)
    n_gates = env.n_gates
    # World 0: drone 0 passes gate 3 while drone 1 crashes alone (no ahead bonus: drone 1 is out).
    # World 1: drone 0 finishes after drone 1 had finished, and drone 1 is no longer racing.
    racing = jnp.array([True, True, True, False])
    passed = jnp.array([True, False, True, False])
    crashed = jnp.array([False, True, False, False])
    finished = jnp.array([False, False, True, False])
    n_before = jnp.array([2, 2, n_gates - 1, n_gates])
    n_after = jnp.array([3, 2, n_gates, n_gates])
    events = Events(passed=passed, finished=finished, crashed=crashed, missed=no, idle=no)
    done = crashed | finished
    outcome = env._race_outcome(state._replace(racing=racing), events, n_before, n_after, done)
    np.testing.assert_allclose(outcome.bonus, [OPPONENT_CRASH_REWARD, 0, 0, 0])
    np.testing.assert_array_equal(outcome.won, [False, False, False, False])
    np.testing.assert_array_equal(outcome.opponent_crashed, [True, False, False, False])
    # Collision: both crash in the same step, no bonus
    both = jnp.array([True, True, False, False])
    events = Events(passed=no, finished=no, crashed=both, missed=no, idle=no)
    outcome = env._race_outcome(state, events, n_before, n_before, both)
    np.testing.assert_array_equal(outcome.collided, [True, True, False, False])
    np.testing.assert_allclose(outcome.bonus, 0.0)
    # A finish before the other drone is a win; against a hovering drone there are no bonuses
    events = Events(passed=finished, finished=finished, crashed=crashed, missed=no, idle=no)
    hover = state._replace(opponent_kind=jnp.full(N_ENVS, HOVER))
    first = jnp.array([2, 2, n_gates - 1, n_gates - 1])
    outcome = env._race_outcome(hover, events, first, first + finished, crashed | finished)
    np.testing.assert_array_equal(outcome.won, [False, False, True, False])
    np.testing.assert_allclose(outcome.bonus, 0.0)


# region Recurrent PPO


@pytest.fixture(scope="module")
def ppo(model: ModelParams) -> RecurrentPPO:
    env = mixed_env(
        (0.5, 0.0, 0.25, 0.25),
        0.5,
        recurrent_opponent=recurrent_opponent(LSTM_POLICY_DIR),
        swap_prob=0.5,
        thrust_scale_prob=0.5,
        rewards=RewardConfig.race(),
    )
    actor, actor_mean = build_recurrent_actor(HORIZON, model, DT, WIDE.own_width)
    config = PPOConfig(n_steps=20, minibatch_size=40, n_epochs=2)
    groups_ppo = RecurrentPPO(env, actor, actor_mean, model, config, arch=WIDE)
    params = groups_ppo.init(jax.random.key(0)).params
    groups = recurrent_param_groups(params)
    return RecurrentPPO(env, actor, actor_mean, model, config, groups, WIDE)


@pytest.mark.integration
def test_minibatches_must_hold_whole_sequences(model: ModelParams) -> None:
    env = mixed_env((1.0, 0.0, 0.0, 0.0))
    actor, actor_mean = build_recurrent_actor(HORIZON, model, DT)
    config = PPOConfig(n_steps=20, minibatch_size=10)
    with pytest.raises(ValueError, match="no whole sequences"):
        RecurrentPPO(env, actor, actor_mean, model, config)


@pytest.mark.integration
def test_replaying_the_rollout_reproduces_its_policy(ppo: RecurrentPPO) -> None:
    """The loss's replay of the LSTM over the sequences gives the rollout's actions and values."""
    state = ppo.init(jax.random.key(1))
    start = state
    schedule = schedule_at(0.0, ppo.config)
    rollout = jax.jit(
        lambda s: jax.lax.scan(
            lambda s, _: ppo._env_step(s, None, schedule.min_log_std), s, None, ppo.config.n_steps
        )
    )
    state, (transitions, _) = rollout(state)
    assert transitions.episode_start[0].all()
    seqs, _, _ = ppo._training_batch(start, transitions, transitions.value, transitions.value)
    mean, value = jax.jit(ppo._evaluate)(state.params, seqs)
    np.testing.assert_allclose(value, transitions.value, rtol=1e-4, atol=1e-4)
    log_std = jnp.maximum(state.params["log_std"], schedule.min_log_std)
    z = (transitions.action - mean) / jnp.exp(log_std)
    log_prob = jnp.sum(-0.5 * z**2 - log_std - 0.5 * jnp.log(2 * jnp.pi), axis=-1)
    np.testing.assert_allclose(log_prob, transitions.log_prob, rtol=1e-4, atol=1e-3)
    # Minibatches keep each agent's sequence together with its start state
    minibatches = ppo._minibatches((seqs, transitions.value, transitions.value), jax.random.key(2))
    mb_seqs, mb_adv, _ = minibatches
    assert mb_adv.shape == (2, ppo.config.n_steps, 2)
    mb_mean, mb_value = jax.vmap(ppo._evaluate, in_axes=(None, 0))(state.params, mb_seqs)
    np.testing.assert_allclose(mb_value, mb_adv, rtol=1e-4, atol=1e-4)
    assert isinstance(mb_seqs, Sequences)


@pytest.mark.integration
def test_frozen_update_trains_only_the_new_layers(ppo: RecurrentPPO) -> None:
    state = ppo.init(jax.random.key(3))
    schedule = schedule_at(0.0, ppo.config)._replace(kept_scale=jnp.asarray(0.0))
    new_state, metrics = ppo.update(state, schedule)
    assert np.isfinite(metrics["value_loss"])
    assert metrics["grad_steps"] > 0
    for net in ("actor", "critic"):
        old, new = state.params[net]["params"], new_state.params[net]["params"]
        for a, b in zip(jax.tree.leaves(old["MLP_0"]), jax.tree.leaves(new["MLP_0"])):
            np.testing.assert_array_equal(a, b)
        for layer in ("opponent", "own"):
            changed = [
                not np.array_equal(a, b)
                for a, b in zip(jax.tree.leaves(old[layer]), jax.tree.leaves(new[layer]))
            ]
            assert any(changed)
    np.testing.assert_array_equal(state.params["log_std"], new_state.params["log_std"])
    lstm_changed = [
        not np.array_equal(a, b)
        for a, b in zip(
            jax.tree.leaves(state.params["lstm"]), jax.tree.leaves(new_state.params["lstm"])
        )
    ]
    assert any(lstm_changed)


# region Controller


@pytest.mark.integration
def test_controller_flies_like_the_training_policy(
    ppo: RecurrentPPO, model: ModelParams, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from lsy_drone_racing.control.attitude_ac_mpc_lstm_multi import AttitudeACMPCLSTMMulti

    state = ppo.init(jax.random.key(4))
    # Opponent statistics that are not the identity, to check that they are applied
    opp_stats = state.opp_stats.update(
        jax.random.normal(jax.random.key(5), (50, N_OPP_OBS)) * 2.0 + 1.0
    )
    meta = {"mode": checkpoint.RECURRENT_MODE, "horizon": HORIZON, "dt": DT, "drone": DRONE}
    meta |= ppo.arch.to_meta()
    checkpoint.save(tmp_path, state.params, state.obs_stats, meta, None, opp_stats)
    monkeypatch.setenv("AC_MPC_LSTM_CHECKPOINT", str(tmp_path))
    config = load_config(CONFIG_DIR / "multi_real_track.toml")
    config.env.freq = 50

    opp_obs, opp_racing, episode_start = ppo.env.observe_opponents(state.env_state)
    carry, h = ppo.lstm_step(
        state.params,
        zero_carry((ppo.env.n_agents,), ppo.arch.lstm_width),
        episode_start,
        opp_stats.normalize(opp_obs),
        opp_racing.astype(jnp.float32),
    )
    mean, _ = ppo.recurrent_policy(
        state.params, state.obs_stats.normalize(state.obs), h, state.mpc_state
    )
    expected = denormalize_action(mean, model)
    world_obs = {k: np.asarray(v[0]) for k, v in obs(state.env_state.data).items()}
    for rank in (0, 1):
        controller = AttitudeACMPCLSTMMulti(world_obs, {"rank": rank}, config)
        action = controller.compute_control(world_obs)
        np.testing.assert_allclose(action, expected[rank], rtol=1e-4, atol=1e-4)
        assert not np.array_equal(controller._carry[1], 0.0)  # The LSTM stepped

    # A disabled opponent ([-1, -1, -1] in the simulator) is out for the rest of the episode
    controller = AttitudeACMPCLSTMMulti(world_obs, {"rank": 0}, config)
    controller.compute_control(world_obs)
    gone = world_obs | {"pos": world_obs["pos"].copy()}
    gone["pos"][1] = -1.0
    controller.compute_control(gone)
    assert controller._opponent_out
    controller.compute_control(world_obs)
    assert controller._opponent_out
