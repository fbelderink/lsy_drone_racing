"""Tests of the own-observation layer of AC-MPC and of the imitation of a trained policy."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from lsy_drone_racing.control.ac_mpc import checkpoint, imitation
from lsy_drone_racing.control.ac_mpc.env import TrainEnv
from lsy_drone_racing.control.ac_mpc.model import load_model_params
from lsy_drone_racing.control.ac_mpc.networks import Critic, build_actor
from lsy_drone_racing.control.ac_mpc.observation import N_OBS
from lsy_drone_racing.control.ac_mpc.ppo import RunningStats
from lsy_drone_racing.envs.race_core import obs
from lsy_drone_racing.utils import load_config

if TYPE_CHECKING:
    from lsy_drone_racing.control.ac_mpc.model import ModelParams

REPO = Path(__file__).parents[3]
POLICY_DIR = REPO / "lsy_drone_racing/control/assets/ac_mpc"
DRONE = "cf21B_500"
DT = 0.02
HORIZON = 2
OWN_WIDTH = 64


@pytest.fixture(scope="module")
def model() -> ModelParams:
    return load_model_params(DRONE)


@pytest.fixture(scope="module")
def saved() -> dict:
    tree, _ = checkpoint.load(POLICY_DIR)
    return tree


@pytest.fixture(scope="module")
def teacher(saved: dict) -> dict:
    return saved["params"]


def teacher_stats(saved: dict) -> RunningStats:
    return RunningStats(jnp.asarray(saved["obs_mean"]), jnp.asarray(saved["obs_var"]), 1.0)


def fresh_params(model: ModelParams, own_width: int, key: jax.Array) -> dict:
    actor, _ = build_actor("mpc", HORIZON, model, DT, own_width)
    actor_key, critic_key = jax.random.split(key)
    return {
        "actor": actor.init(actor_key, jnp.zeros(N_OBS)),
        "critic": Critic(own_width).init(critic_key, jnp.zeros(N_OBS)),
        "log_std": jnp.zeros(4),
    }


def demonstrations(
    model: ModelParams, teacher: dict, n: int, key: jax.Array
) -> imitation.Demonstrations:
    """The teacher's actions and values on random normalized observations."""
    obs_key, state_key = jax.random.split(key)
    observations = jax.random.normal(obs_key, (n, N_OBS))
    mpc_state = 0.3 * jax.random.normal(state_key, (n, 12))
    teacher_mean = build_actor("mpc", HORIZON, model, DT)[1]
    action = jax.vmap(teacher_mean, in_axes=(None, 0, 0))(teacher["actor"], observations, mpc_state)
    value = jax.vmap(Critic().apply, in_axes=(None, 0))(teacher["critic"], observations)
    return imitation.Demonstrations(observations, mpc_state, action, value)


# region Own layer


@pytest.mark.unit
def test_own_layer_sits_before_the_mlp(model: ModelParams) -> None:
    params = fresh_params(model, OWN_WIDTH, jax.random.key(0))
    for net in ("actor", "critic"):
        layers = params[net]["params"]
        assert layers["own"]["kernel"].shape == (N_OBS, OWN_WIDTH)
        assert layers["MLP_0"]["Dense_0"]["kernel"].shape == (OWN_WIDTH, 256)
    plain = fresh_params(model, 0, jax.random.key(0))
    assert set(plain["actor"]["params"]) == {"MLP_0"}  # Trained policies keep loading
    with pytest.raises(ValueError, match="AC-MLP"):
        build_actor("mlp", HORIZON, model, DT, OWN_WIDTH)


@pytest.mark.integration
def test_load_policy_builds_the_own_layer(model: ModelParams, tmp_path: Path, saved: dict) -> None:
    params = fresh_params(model, OWN_WIDTH, jax.random.key(1))
    stats = teacher_stats(saved)
    meta = {"mode": "mpc", "horizon": HORIZON, "dt": DT, "drone": DRONE, "own_width": OWN_WIDTH}
    checkpoint.save(tmp_path, params, stats, meta)
    act, _ = checkpoint.load_policy(tmp_path)
    world = TrainEnv(load_config(REPO / "config/real_track.toml"), 1, 0, "cpu").reset()
    drone_obs = jax.tree.map(lambda v: v[0, 0], obs(world.data))
    assert np.all(np.isfinite(act(drone_obs)))


# region Imitation


@pytest.mark.unit
def test_front_start_copies_the_later_layers(model: ModelParams, teacher: dict) -> None:
    fresh = fresh_params(model, OWN_WIDTH, jax.random.key(2))
    params, fitted = imitation.start_params(fresh, teacher, "front")
    for net in ("actor", "critic"):
        mlp, mask = params[net]["params"]["MLP_0"], fitted[net]["params"]["MLP_0"]
        for name in ("Dense_1", "Dense_2"):
            np.testing.assert_array_equal(
                mlp[name]["kernel"], teacher[net]["params"]["MLP_0"][name]["kernel"]
            )
            assert all(v == 0.0 for v in jax.tree.leaves(mask[name]))
        np.testing.assert_array_equal(
            mlp["Dense_0"]["kernel"], fresh[net]["params"]["MLP_0"]["Dense_0"]["kernel"]
        )
        assert all(v == 1.0 for v in jax.tree.leaves(mask["Dense_0"]))
        assert all(v == 1.0 for v in jax.tree.leaves(fitted[net]["params"]["own"]))
    np.testing.assert_array_equal(params["log_std"], teacher["log_std"])
    np.testing.assert_array_equal(fitted["log_std"], 0.0)


@pytest.mark.unit
def test_full_start_fits_every_layer(model: ModelParams, teacher: dict) -> None:
    fresh = fresh_params(model, OWN_WIDTH, jax.random.key(3))
    params, fitted = imitation.start_params(fresh, teacher, "full")
    for a, b in zip(jax.tree.leaves(params["actor"]), jax.tree.leaves(fresh["actor"])):
        np.testing.assert_array_equal(a, b)
    assert all(v == 1.0 for v in jax.tree.leaves((fitted["actor"], fitted["critic"])))
    np.testing.assert_array_equal(params["log_std"], teacher["log_std"])


@pytest.mark.unit
def test_imitation_loss_is_zero_for_the_teacher_itself(model: ModelParams, teacher: dict) -> None:
    data = demonstrations(model, teacher, 64, jax.random.key(4))
    actor_mean = build_actor("mpc", HORIZON, model, DT)[1]
    loss, (action_mse, value_mse) = imitation.imitation_loss(
        jax.tree.map(jnp.asarray, teacher), actor_mean, Critic(), data, jnp.asarray(1.0)
    )
    assert float(loss) == pytest.approx(0.0, abs=1e-10)
    assert float(action_mse) == pytest.approx(0.0, abs=1e-10)


@pytest.mark.integration
@pytest.mark.parametrize("mode", ["front", "full"])
def test_fit_moves_towards_the_teacher(
    model: ModelParams, teacher: dict, mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(imitation, "CHUNK_ITERS", 50)
    monkeypatch.setattr(imitation, "BATCH_SIZE", 256)
    data = demonstrations(model, teacher, 512, jax.random.key(5))
    actor_mean = build_actor("mpc", HORIZON, model, DT, OWN_WIDTH)[1]
    critic = Critic(OWN_WIDTH)
    fresh = fresh_params(model, OWN_WIDTH, jax.random.key(6))
    start, fitted = imitation.start_params(fresh, jax.tree.map(jnp.asarray, teacher), mode)
    scale = jnp.maximum(data.value.var(), 1e-6)
    before, _ = imitation.imitation_loss(start, actor_mean, critic, data, scale)
    params = imitation.fit(start, fitted, actor_mean, critic, data, jax.random.key(7), 0.0)
    after, _ = imitation.imitation_loss(params, actor_mean, critic, data, scale)
    assert float(after) < 0.5 * float(before)
    # Fixed parameters stay as they were
    for p, s, f in zip(jax.tree.leaves(params), jax.tree.leaves(start), jax.tree.leaves(fitted)):
        if np.all(f == 0.0):
            np.testing.assert_array_equal(p, s)


@pytest.mark.integration
def test_recorded_demonstrations_hold_the_teachers_outputs(
    model: ModelParams, teacher: dict, saved: dict
) -> None:
    env = TrainEnv(load_config(REPO / "config/real_track.toml"), 2, 0, "cpu")
    stats = teacher_stats(saved)
    teacher_mean = build_actor("mpc", HORIZON, model, DT)[1]
    params = jax.tree.map(jnp.asarray, teacher)
    data = imitation.record_demonstrations(
        env, teacher_mean, model, params, stats, jax.random.key(8), n_steps=5
    )
    assert data.obs.shape == (10, N_OBS)
    assert data.value.shape == (10,)
    action = jax.vmap(teacher_mean, in_axes=(None, 0, 0))(params["actor"], data.obs, data.mpc_state)
    np.testing.assert_allclose(data.action, action, rtol=1e-4, atol=1e-5)
    assert not np.allclose(data.obs[0], data.obs[2])  # The drones moved


# region Training script


@pytest.mark.unit
def test_training_refuses_a_warm_start_together_with_an_imitation(tmp_path: Path) -> None:
    sys.path.insert(0, str(REPO / "scripts"))
    from train_ac_mpc import main

    with pytest.raises(ValueError, match="not both"):
        main(str(tmp_path), init_from=str(POLICY_DIR), imitate_from=str(POLICY_DIR), device="cpu")
    with pytest.raises(ValueError, match="imitate it instead"):
        main(str(tmp_path), init_from=str(POLICY_DIR), own_width=OWN_WIDTH, device="cpu")
