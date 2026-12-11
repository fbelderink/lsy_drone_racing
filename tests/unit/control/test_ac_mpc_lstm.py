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
    STAGGER,
    STAGGER_GATE_MARGIN,
    TAKEOFF_STEPS,
    THRUST_SCALE_RANGE,
    TrainEnv,
    other_drone,
    swap_drones,
    true_gates_obs,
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
    OPPONENT_KINDS,
    Critic,
    OpponentNet,
    RecurrentArch,
    RecurrentCritic,
    build_actor,
    build_recurrent_actor,
    initial_carry,
)
from lsy_drone_racing.control.ac_mpc.observation import N_OBS, gate_pose, pass_frame
from lsy_drone_racing.control.ac_mpc.opponent_obs import N_OPP_OBS, opponent_input, opponent_out
from lsy_drone_racing.control.ac_mpc.opponents import (
    JaxOpponent,
    policy_opponent,
    recurrent_opponent,
)
from lsy_drone_racing.control.ac_mpc.ppo import OBS_CLIP, PPOConfig, schedule_at
from lsy_drone_racing.control.ac_mpc.ppo_recurrent import RecurrentPPO, Sequences, reset_carry
from lsy_drone_racing.control.ac_mpc.reward import (
    AHEAD_REWARD,
    BEHIND_REWARD,
    CRASH_REWARD,
    FINISH_REWARD,
    GATE_REWARD,
    OPPONENT_CRASH_REWARD,
    OVERTAKE_REWARD,
    RACE_CRASH_REWARD,
    Events,
    RewardConfig,
    race_bonus,
    race_gate_reward,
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
    from lsy_drone_racing.control.ac_mpc.env import EnvState
    from lsy_drone_racing.control.ac_mpc.model import ModelParams

REPO = Path(__file__).parents[3]
CONFIG_DIR = REPO / "config"
POLICY_DIR = REPO / "lsy_drone_racing/control/assets/ac_mpc"
LSTM_POLICY_DIR = REPO / "lsy_drone_racing/control/assets/ac_mpc_lstm"
INPUT64_DIR = REPO / "lsy_drone_racing/control/assets/ac_mpc_input64"
DRONE = "cf21B_500"
DT = 0.02
HORIZON = 2
N_ENVS = 2
WIDE = RecurrentArch("lstm", 32, 64)


@pytest.fixture(scope="module")
def model() -> ModelParams:
    return load_model_params(DRONE)


def recurrent_params(
    model: ModelParams, key: jax.Array, arch: RecurrentArch = RecurrentArch()
) -> dict:
    """Fresh recurrent parameters, as `RecurrentPPO.init` builds them."""
    actor, _ = build_recurrent_actor(HORIZON, model, DT, arch.own_width)
    keys = jax.random.split(key, 4)
    obs_, h = jnp.zeros(N_OBS), jnp.zeros(arch.width)
    net = OpponentNet(arch.kind, arch.width)
    start = initial_carry(arch)
    return {
        "actor": actor.init(keys[0], obs_, h),
        "critic": RecurrentCritic(arch.own_width).init(keys[1], obs_, h),
        "opponent": {
            "actor": net.init(keys[2], start, jnp.zeros(N_OPP_OBS)),
            "critic": net.init(keys[3], start, jnp.zeros(N_OPP_OBS)),
        },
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


def assert_flies_like(
    model: ModelParams, params: dict, arch: RecurrentArch, saved: dict, own_width: int, seed: int
) -> None:
    """The recurrent policy's actions and values equal the trained policy's, with any opponent."""
    _, mean = build_recurrent_actor(HORIZON, model, DT, arch.own_width)
    _, old_mean = build_actor("mpc", HORIZON, model, DT, own_width)
    rng = np.random.default_rng(seed)
    # Includes observations at the clip bounds, where a pass-through is tightest
    for obs_ in (
        jnp.asarray(rng.normal(size=N_OBS), dtype=jnp.float32),
        jnp.full(N_OBS, -OBS_CLIP),
        jnp.full(N_OBS, OBS_CLIP),
    ):
        x0 = jnp.asarray(rng.normal(scale=0.3, size=12), dtype=jnp.float32)
        expected = old_mean(saved["actor"], obs_, x0)
        expected_value = Critic(own_width).apply(saved["critic"], obs_)
        for h in (jnp.zeros(arch.width), jnp.asarray(rng.normal(size=arch.width), jnp.float32)):
            np.testing.assert_allclose(
                mean(params["actor"], obs_, h, x0), expected, rtol=1e-4, atol=1e-5
            )
            np.testing.assert_allclose(
                RecurrentCritic(arch.own_width).apply(params["critic"], obs_, h),
                expected_value,
                rtol=1e-4,
                atol=1e-4,
            )


@pytest.mark.unit
def test_taken_over_policy_flies_unchanged_with_any_opponent(model: ModelParams) -> None:
    saved, _ = checkpoint.load(POLICY_DIR)
    params = recurrent_params_from(saved["params"], recurrent_params(model, jax.random.key(0)))
    assert_flies_like(model, params, RecurrentArch(), saved["params"], 0, seed=0)
    np.testing.assert_array_equal(params["log_std"], saved["params"]["log_std"])
    for net in ("actor", "critic"):
        np.testing.assert_array_equal(params[net]["params"]["opponent"]["kernel"], 0.0)


@pytest.mark.unit
def test_own_layer_starts_as_an_exact_copy_of_the_taken_over_policy(model: ModelParams) -> None:
    saved, _ = checkpoint.load(POLICY_DIR)
    params = recurrent_params_from(
        saved["params"], recurrent_params(model, jax.random.key(0), WIDE)
    )
    assert_flies_like(model, params, WIDE, saved["params"], 0, seed=1)
    # The own layer's extra units start random, but without effect
    own = params["actor"]["params"]["own"]
    assert own["kernel"].shape == (N_OBS, WIDE.own_width)
    assert np.any(own["kernel"][:, N_OBS:] != 0)
    np.testing.assert_array_equal(
        params["actor"]["params"]["MLP_0"]["Dense_0"]["kernel"][N_OBS:], 0
    )


@pytest.mark.unit
@pytest.mark.parametrize("kind", OPPONENT_KINDS)
def test_trained_own_layer_is_copied(model: ModelParams, kind: str) -> None:
    saved, meta = checkpoint.load(INPUT64_DIR)
    arch = RecurrentArch(kind, 32, meta["own_width"])
    params = recurrent_params_from(
        saved["params"], recurrent_params(model, jax.random.key(2), arch)
    )
    assert_flies_like(model, params, arch, saved["params"], meta["own_width"], seed=2)
    for net in ("actor", "critic"):
        np.testing.assert_array_equal(
            params[net]["params"]["own"]["kernel"], saved["params"][net]["params"]["own"]["kernel"]
        )


@pytest.mark.unit
def test_trained_own_layer_needs_its_place(model: ModelParams) -> None:
    saved, _ = checkpoint.load(INPUT64_DIR)
    for arch in (RecurrentArch(), RecurrentArch("gru", 32, 128)):
        fresh = recurrent_params(model, jax.random.key(3), arch)
        with pytest.raises(ValueError, match="own layer"):
            recurrent_params_from(saved["params"], fresh)


@pytest.mark.unit
def test_pass_through_needs_room_for_the_observation() -> None:
    own = {"kernel": jnp.zeros((N_OBS, N_OBS - 1)), "bias": jnp.zeros(N_OBS - 1)}
    first = {"kernel": jnp.zeros((N_OBS, 8)), "bias": jnp.zeros(8)}
    with pytest.raises(ValueError, match="cannot pass"):
        pass_through(own, first)


@pytest.mark.unit
def test_arch_from_meta_defaults_to_the_first_lstm_policy() -> None:
    assert RecurrentArch.from_meta({}) == RecurrentArch("lstm", LSTM_WIDTH, 0)
    assert RecurrentArch.from_meta({"lstm_width": 32, "own_width": 64}) == WIDE  # LSTM-32 run
    gru = RecurrentArch("gru", 32, 64)
    assert RecurrentArch.from_meta(gru.to_meta()) == gru
    _, meta = checkpoint.load(LSTM_POLICY_DIR)
    assert RecurrentArch.from_meta(meta) == RecurrentArch("lstm", 16, 0)
    with pytest.raises(ValueError, match="Unknown opponent network"):
        RecurrentArch("transformer")


@pytest.mark.unit
@pytest.mark.parametrize("kind", OPPONENT_KINDS)
def test_opponent_net_steps(kind: str) -> None:
    arch = RecurrentArch(kind, 32)
    net = OpponentNet(kind, 32)
    start = initial_carry(arch)
    params = net.init(jax.random.key(4), start, jnp.zeros(N_OPP_OBS))
    x1, x2 = jnp.ones(N_OPP_OBS), -jnp.ones(N_OPP_OBS)
    after_x1, h = net.apply(params, start, x1)
    assert h.shape == (32,)
    assert jax.tree.map(jnp.shape, after_x1) == jax.tree.map(jnp.shape, start)
    # The same input after different histories: only the recurrent networks remember
    _, h_after_x1 = net.apply(params, after_x1, x2)
    _, h_after_x2 = net.apply(params, net.apply(params, start, x2)[0], x2)
    assert np.allclose(h_after_x1, h_after_x2) == (kind == "mlp")
    batch = initial_carry(arch, (5,))
    assert all(x.shape[0] == 5 for x in jax.tree.leaves(batch))


@pytest.mark.unit
def test_old_shared_lstm_goes_to_actor_and_critic() -> None:
    tree, _ = checkpoint.load(LSTM_POLICY_DIR)
    assert "lstm" not in tree["params"]
    nets = tree["params"]["opponent"]
    for a, c in zip(jax.tree.leaves(nets["actor"]), jax.tree.leaves(nets["critic"]), strict=True):
        np.testing.assert_array_equal(a, c)


@pytest.mark.unit
def test_reset_carry_zeroes_only_new_episodes() -> None:
    carry = {
        "actor": (jnp.ones((3, LSTM_WIDTH)), 2 * jnp.ones((3, LSTM_WIDTH))),
        "critic": jnp.ones((3, 0)),
    }
    reset = reset_carry(carry, jnp.array([False, True, False]))
    c, h = reset["actor"]
    np.testing.assert_array_equal(c[1], 0.0)
    np.testing.assert_array_equal(h[1], 0.0)
    np.testing.assert_array_equal(c[jnp.array([0, 2])], 1.0)
    np.testing.assert_array_equal(h[jnp.array([0, 2])], 2.0)
    assert reset["critic"].shape == (3, 0)


@pytest.mark.unit
@pytest.mark.parametrize("own_copied", [False, True])
def test_param_groups_keep_only_the_taken_over_parameters(
    model: ModelParams, own_copied: bool
) -> None:
    params = recurrent_params(model, jax.random.key(1), WIDE)
    is_actor, is_kept = recurrent_param_groups(params, own_copied)
    assert all(v == 0.0 for v in jax.tree.leaves(is_actor))
    own = 1.0 if own_copied else 0.0
    for net in ("actor", "critic"):
        assert all(v == 1.0 for v in jax.tree.leaves(is_kept[net]["params"]["MLP_0"]))
        assert all(v == 0.0 for v in jax.tree.leaves(is_kept[net]["params"]["opponent"]))
        assert all(v == own for v in jax.tree.leaves(is_kept[net]["params"]["own"]))
    assert all(v == 0.0 for v in jax.tree.leaves(is_kept["opponent"]))
    np.testing.assert_array_equal(is_kept["log_std"], 1.0)


# region Race rewards


@pytest.mark.unit
def test_race_rewards_raise_the_crash_penalty() -> None:
    no, yes = jnp.asarray(False), jnp.asarray(True)
    pos, ang_vel, zero = jnp.zeros(3), jnp.zeros(3), jnp.asarray(0)
    config = RewardConfig.race()
    assert config.crash == RACE_CRASH_REWARD < RewardConfig().crash
    for events in (Events(no, no, yes, no, no), Events(no, no, no, no, yes)):  # Crash, idle
        assert step_reward(pos, pos, pos, ang_vel, zero, events, config.crash) == RACE_CRASH_REWARD


@pytest.mark.unit
@pytest.mark.parametrize(
    ("lead_before", "lead_after", "opp_in_race", "finished", "reward"),
    [
        (0, 1, True, False, OVERTAKE_REWARD),  # Level, then first through the gate
        (-1, 0, True, False, BEHIND_REWARD),  # Draws level
        (-2, -1, True, False, BEHIND_REWARD),  # Stays behind
        (1, 2, True, False, AHEAD_REWARD),  # Stays ahead
        (0, 0, True, False, BEHIND_REWARD),  # Both through the same gate in one step
        (0, 1, True, True, OVERTAKE_REWARD),  # The finish follows the same rule
        (1, 2, True, True, AHEAD_REWARD),
        (-1, 0, False, False, GATE_REWARD),  # The other drone is out (or hovers): alone
        (-1, 0, False, True, FINISH_REWARD),
    ],
)
def test_race_gate_reward(
    lead_before: int, lead_after: int, opp_in_race: bool, finished: bool, reward: float
) -> None:
    args = tuple(jnp.asarray(a) for a in (lead_before, lead_after, opp_in_race, finished))
    assert race_gate_reward(*args, RewardConfig.race()) == reward


@pytest.mark.unit
def test_default_rewards_ignore_the_other_drone() -> None:
    for lead_before, lead_after in ((0, 1), (1, 2), (-1, 0)):
        for finished in (False, True):
            args = (lead_before, lead_after, True, finished)
            reward = race_gate_reward(*(jnp.asarray(a) for a in args), RewardConfig())
            assert reward == (FINISH_REWARD if finished else GATE_REWARD)
    assert race_bonus(jnp.asarray(True), jnp.asarray(True), RewardConfig()) == 0.0


@pytest.mark.unit
def test_pass_reward_replaces_the_gate_reward() -> None:
    no, yes = jnp.asarray(False), jnp.asarray(True)
    pos, ang_vel, zero = jnp.zeros(3), jnp.zeros(3), jnp.asarray(0)
    passed = Events(yes, no, no, no, no)
    finished = Events(yes, yes, no, no, no)
    assert step_reward(pos, pos, pos, ang_vel, zero, passed) == GATE_REWARD
    assert step_reward(pos, pos, pos, ang_vel, zero, finished) == FINISH_REWARD
    pass_reward = jnp.asarray(OVERTAKE_REWARD)
    for events in (passed, finished):
        reward = step_reward(pos, pos, pos, ang_vel, zero, events, CRASH_REWARD, pass_reward)
        assert reward == OVERTAKE_REWARD


@pytest.mark.unit
@pytest.mark.parametrize(
    ("survived", "opp_crashed", "bonus"),
    [
        (True, True, OPPONENT_CRASH_REWARD),  # Outlasted the other drone
        (False, True, 0.0),  # Collision: both out
        (True, False, 0.0),
    ],
)
def test_race_bonus(survived: bool, opp_crashed: bool, bonus: float) -> None:
    args = (jnp.asarray(survived), jnp.asarray(opp_crashed))
    assert race_bonus(*args, RewardConfig.race()) == bonus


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


def constant_opponent(value: float) -> JaxOpponent:
    """Opponent on drone 1 that always commands `value` on every input."""
    return JaxOpponent((1,), lambda world_obs, rank: jnp.full(4, value))


@pytest.mark.integration
def test_each_world_flies_the_fixed_opponent_it_drew() -> None:
    env = mixed_env((0.0, 1.0, 0.0, 0.0), opponent=(constant_opponent(1.0), constant_opponent(2.0)))
    state = env.reset()
    assert set(np.asarray(state.fixed_index)) <= {0, 1}
    state = state._replace(fixed_index=jnp.array([1, 0]))
    actions, _ = env._mixed_actions(state, jnp.zeros((N_ENVS, 2, 4)))
    np.testing.assert_array_equal(actions[:, 1], [[2.0] * 4, [1.0] * 4])


@pytest.mark.unit
def test_several_opponents_need_an_opponent_mix() -> None:
    config = load_config(CONFIG_DIR / "multi_real_track.toml")
    opponents = (constant_opponent(1.0), constant_opponent(2.0))
    with pytest.raises(ValueError, match="need an opponent mix"):
        TrainEnv(config, N_ENVS, 0, "cpu", opponent=opponents)


def distances_before_gate(state: EnvState) -> np.ndarray:
    """Distance of each drone before its start gate's plane with shape (n_envs, 2)."""
    agents = true_gates_obs(state.data)
    pos = state.data.sim_data.states.pos
    distances = np.zeros((N_ENVS, 2))
    for world in range(N_ENVS):
        own = jax.tree.map(lambda v: v[2 * world], agents)
        gate_pos, rot = gate_pose(own, own["n_gates_passed"])
        distances[world] = -np.asarray((pos[world] - gate_pos) @ rot[:, 0])
    return distances


@pytest.mark.integration
@pytest.mark.parametrize("swap_prob", [0.0, 1.0])
def test_fixed_opponent_starts_mid_track_ahead_of_drone_0(swap_prob: float) -> None:
    opponent = constant_opponent(0.0)
    env = mixed_env((0.0, 1.0, 0.0, 0.0), 0.0, opponent=opponent, swap_prob=swap_prob)
    distances = distances_before_gate(env.reset())
    lead = distances[:, 0] - distances[:, 1]
    clipped = np.isclose(distances[:, 1], STAGGER_GATE_MARGIN, atol=1e-4)
    assert np.all((lead >= STAGGER[0] - 1e-5) | clipped)
    assert np.all(lead <= STAGGER[1] + 1e-5)
    assert np.all(distances[:, 1] >= STAGGER_GATE_MARGIN - 1e-4)
    self_play = distances_before_gate(mixed_env((1.0, 0.0, 0.0, 0.0), 0.0).reset())
    np.testing.assert_allclose(self_play[:, 0], self_play[:, 1], atol=1e-5)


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
    assert opponent.start_carry[1].shape == (LSTM_WIDTH,)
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
    # World 0: drone 0 passes gate 3 while drone 1 crashes alone.
    # World 1: drone 0 finishes after drone 1 had finished, and drone 1 is no longer racing.
    racing = jnp.array([True, True, True, False])
    passed = jnp.array([True, False, True, False])
    crashed = jnp.array([False, True, False, False])
    finished = jnp.array([False, False, True, False])
    n_before = jnp.array([2, 2, n_gates - 1, n_gates])
    events = Events(passed=passed, finished=finished, crashed=crashed, missed=no, idle=no)
    outcome = env._race_outcome(state._replace(racing=racing), events, n_before)
    np.testing.assert_allclose(outcome.bonus, [OPPONENT_CRASH_REWARD, 0, 0, 0])
    np.testing.assert_array_equal(outcome.won, [False, False, False, False])
    np.testing.assert_array_equal(outcome.opponent_crashed, [True, False, False, False])
    # Collision: both crash in the same step, no bonus
    both = jnp.array([True, True, False, False])
    events = Events(passed=no, finished=no, crashed=both, missed=no, idle=no)
    outcome = env._race_outcome(state, events, n_before)
    np.testing.assert_array_equal(outcome.collided, [True, True, False, False])
    np.testing.assert_allclose(outcome.bonus, 0.0)
    # A finish before the other drone is a win; against a hovering drone there are no bonuses
    events = Events(passed=finished, finished=finished, crashed=crashed, missed=no, idle=no)
    hover = state._replace(opponent_kind=jnp.full(N_ENVS, HOVER))
    first = jnp.array([2, 2, n_gates - 1, n_gates - 1])
    outcome = env._race_outcome(hover, events, first)
    np.testing.assert_array_equal(outcome.won, [False, False, True, False])
    np.testing.assert_allclose(outcome.bonus, 0.0)


@pytest.mark.integration
def test_pass_rewards_follow_the_lead() -> None:
    env = mixed_env((1.0, 0.0, 0.0, 0.0), rewards=RewardConfig.race())
    state = env.reset()  # Two worlds, both self-play
    no = jnp.zeros(2 * N_ENVS, dtype=bool)
    # World 0: drone 0 takes the lead, drone 1 passes nothing. World 1: drone 1 has finished
    # (out of the race), drone 0 passes a gate behind it.
    n_before = jnp.array([2, 2, 4, env.n_gates])
    n_after = jnp.array([3, 2, 5, env.n_gates])
    racing = jnp.array([True, True, True, False])
    events = Events(passed=n_after > n_before, finished=no, crashed=no, missed=no, idle=no)
    rewards = env._pass_rewards(state._replace(racing=racing), events, n_before, n_after)
    np.testing.assert_allclose(rewards[jnp.array([0, 2])], [OVERTAKE_REWARD, GATE_REWARD])
    hover = state._replace(opponent_kind=jnp.full(N_ENVS, HOVER))
    rewards = env._pass_rewards(hover, events, n_before, n_after)
    np.testing.assert_allclose(rewards[0], GATE_REWARD)


# region Recurrent PPO


@pytest.fixture(scope="module")
def ppo(model: ModelParams) -> RecurrentPPO:
    return recurrent_ppo(model, WIDE)


def recurrent_ppo(model: ModelParams, arch: RecurrentArch) -> RecurrentPPO:
    fixed = policy_opponent(POLICY_DIR, (1,))
    env = mixed_env(
        (0.4, 0.2, 0.2, 0.2),
        0.5,
        opponent=(fixed, fixed),
        recurrent_opponent=recurrent_opponent(LSTM_POLICY_DIR),
        swap_prob=0.5,
        thrust_scale_prob=0.5,
        rewards=RewardConfig.race(),
    )
    actor, actor_mean = build_recurrent_actor(HORIZON, model, DT, arch.own_width)
    config = PPOConfig(n_steps=20, minibatch_size=40, n_epochs=2)
    groups_ppo = RecurrentPPO(env, actor, actor_mean, model, config, arch=arch)
    params = groups_ppo.init(jax.random.key(0)).params
    groups = recurrent_param_groups(params)
    return RecurrentPPO(env, actor, actor_mean, model, config, groups, arch)


@pytest.mark.integration
def test_minibatches_must_hold_whole_sequences(model: ModelParams) -> None:
    env = mixed_env((1.0, 0.0, 0.0, 0.0))
    actor, actor_mean = build_recurrent_actor(HORIZON, model, DT)
    config = PPOConfig(n_steps=20, minibatch_size=10)
    with pytest.raises(ValueError, match="no whole sequences"):
        RecurrentPPO(env, actor, actor_mean, model, config)


@pytest.mark.integration
def test_replaying_the_rollout_reproduces_its_policy(ppo: RecurrentPPO) -> None:
    """The loss's replay of the opponent networks gives the rollout's actions and values."""
    check_replay(ppo)


@pytest.mark.integration
@pytest.mark.parametrize("kind", ["mlp", "rnn", "gru"])
def test_replay_works_for_every_opponent_net(model: ModelParams, kind: str) -> None:
    check_replay(recurrent_ppo(model, RecurrentArch(kind, 32, 64)))


def check_replay(ppo: RecurrentPPO) -> None:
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
    for net in ("actor", "critic"):
        old, new = state.params["opponent"][net], new_state.params["opponent"][net]
        assert any(
            not np.array_equal(a, b) for a, b in zip(jax.tree.leaves(old), jax.tree.leaves(new))
        )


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
    carry, h = ppo.opponent_step(
        state.params,
        ppo.initial_carry(ppo.env.n_agents),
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
        assert not np.array_equal(controller._carry[1], 0.0)  # The opponent network stepped

    # A disabled opponent ([-1, -1, -1] in the simulator) is out for the rest of the episode
    controller = AttitudeACMPCLSTMMulti(world_obs, {"rank": 0}, config)
    controller.compute_control(world_obs)
    gone = world_obs | {"pos": world_obs["pos"].copy()}
    gone["pos"][1] = -1.0
    controller.compute_control(gone)
    assert controller._opponent_out
    controller.compute_control(world_obs)
    assert controller._opponent_out
