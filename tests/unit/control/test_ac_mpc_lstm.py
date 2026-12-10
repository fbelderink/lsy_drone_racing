"""Tests of the recurrent AC-MPC policy with an opponent LSTM and its training."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.spatial.transform import Rotation as R

from lsy_drone_racing.control.ac_mpc import checkpoint
from lsy_drone_racing.control.ac_mpc.env import HOVER, SELF_PLAY, TAKEOFF_STEPS, TrainEnv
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
    RecurrentCritic,
    build_actor,
    build_recurrent_actor,
    zero_carry,
)
from lsy_drone_racing.control.ac_mpc.observation import N_OBS, pass_frame
from lsy_drone_racing.control.ac_mpc.opponent_obs import N_OPP_OBS, opponent_input, opponent_out
from lsy_drone_racing.control.ac_mpc.opponents import policy_opponent
from lsy_drone_racing.control.ac_mpc.ppo import PPOConfig, schedule_at
from lsy_drone_racing.control.ac_mpc.ppo_recurrent import RecurrentPPO, Sequences, reset_carry
from lsy_drone_racing.control.ac_mpc.warm_start import recurrent_param_groups, recurrent_params_from
from lsy_drone_racing.envs.race_core import obs
from lsy_drone_racing.utils import load_config

if TYPE_CHECKING:
    from lsy_drone_racing.control.ac_mpc.model import ModelParams
    from lsy_drone_racing.control.ac_mpc.opponents import JaxOpponent

REPO = Path(__file__).parents[3]
CONFIG_DIR = REPO / "config"
POLICY_DIR = REPO / "lsy_drone_racing/control/assets/ac_mpc"
DRONE = "cf21B_500"
DT = 0.02
HORIZON = 2
N_ENVS = 2


@pytest.fixture(scope="module")
def model() -> ModelParams:
    return load_model_params(DRONE)


def recurrent_params(model: ModelParams, key: jax.Array) -> dict:
    """Fresh recurrent parameters, as `RecurrentPPO.init` builds them."""
    actor, _ = build_recurrent_actor(HORIZON, model, DT)
    keys = jax.random.split(key, 3)
    obs_, h = jnp.zeros(N_OBS), jnp.zeros(LSTM_WIDTH)
    return {
        "actor": actor.init(keys[0], obs_, h),
        "critic": RecurrentCritic().init(keys[1], obs_, h),
        "lstm": OpponentLSTM().init(keys[2], zero_carry(), jnp.zeros(N_OPP_OBS)),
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
    params = recurrent_params(model, jax.random.key(1))
    is_actor, is_kept = recurrent_param_groups(params)
    assert all(v == 0.0 for v in jax.tree.leaves(is_actor))
    for net in ("actor", "critic"):
        assert all(v == 1.0 for v in jax.tree.leaves(is_kept[net]["params"]["MLP_0"]))
        assert all(v == 0.0 for v in jax.tree.leaves(is_kept[net]["params"]["opponent"]))
    assert all(v == 0.0 for v in jax.tree.leaves(is_kept["lstm"]))
    np.testing.assert_array_equal(is_kept["log_std"], 1.0)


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
    mix: tuple[float, float, float],
    track_start_prob: float = 1.0,
    opponent: JaxOpponent | None = None,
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
    )


@pytest.mark.unit
def test_opponent_mix_must_fit() -> None:
    config = load_config(CONFIG_DIR / "multi_real_track.toml")
    single = load_config(CONFIG_DIR / "real_track.toml")
    with pytest.raises(ValueError, match="two drones"):
        TrainEnv(single, N_ENVS, 0, "cpu", opponent_mix=(0.0, 0.0, 1.0))
    with pytest.raises(ValueError, match="summing to 1"):
        TrainEnv(config, N_ENVS, 0, "cpu", opponent_mix=(0.5, 0.0, 0.0))
    with pytest.raises(ValueError, match="no opponent"):
        TrainEnv(config, N_ENVS, 0, "cpu", opponent_mix=(0.5, 0.5, 0.0))


@pytest.mark.integration
@pytest.mark.parametrize("track_start_prob", [1.0, 0.0])
def test_hovering_opponent_holds_its_point_and_only_drone_0_trains(track_start_prob: float) -> None:
    env = mixed_env((0.0, 0.0, 1.0), track_start_prob)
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
    env = mixed_env((0.0, 1.0, 0.0), 0.0, opponent=opponent)
    state = env.reset()
    world_obs = obs(state.data)
    expected = opponent.actions(world_obs, state.new_episode, None)[:, 0]
    actions = env._mixed_actions(state, jnp.zeros((N_ENVS, 2, 4)))
    np.testing.assert_allclose(actions[:, 1], expected, atol=1e-6)


@pytest.mark.integration
def test_self_play_makes_both_drones_agents() -> None:
    env = mixed_env((1.0, 0.0, 0.0))
    state = env.reset()
    assert (state.opponent_kind == SELF_PLAY).all()
    assert env.active(state).all()
    action = jnp.arange(env.n_agents * 4, dtype=jnp.float32).reshape(N_ENVS, 2, 4)
    np.testing.assert_array_equal(env._mixed_actions(state, action), action)


# region Recurrent PPO


@pytest.fixture(scope="module")
def ppo(model: ModelParams) -> RecurrentPPO:
    env = mixed_env((0.5, 0.0, 0.5), 0.5)
    actor, actor_mean = build_recurrent_actor(HORIZON, model, DT)
    config = PPOConfig(n_steps=20, minibatch_size=40, n_epochs=2)
    groups_ppo = RecurrentPPO(env, actor, actor_mean, model, config)
    params = groups_ppo.init(jax.random.key(0)).params
    return RecurrentPPO(env, actor, actor_mean, model, config, recurrent_param_groups(params))


@pytest.mark.integration
def test_minibatches_must_hold_whole_sequences(model: ModelParams) -> None:
    env = mixed_env((1.0, 0.0, 0.0))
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
        changed = [
            not np.array_equal(a, b)
            for a, b in zip(jax.tree.leaves(old["opponent"]), jax.tree.leaves(new["opponent"]))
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
    checkpoint.save(tmp_path, state.params, state.obs_stats, meta, None, opp_stats)
    monkeypatch.setenv("AC_MPC_LSTM_CHECKPOINT", str(tmp_path))
    config = load_config(CONFIG_DIR / "multi_real_track.toml")
    config.env.freq = 50

    opp_obs, opp_racing, episode_start = ppo.env.observe_opponents(state.env_state)
    carry, h = ppo.lstm_step(
        state.params,
        zero_carry((ppo.env.n_agents,)),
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
