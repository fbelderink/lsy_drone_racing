"""Save and load trained policies: network parameters, observation statistics and settings."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np
from flax import serialization

from lsy_drone_racing.control.ac_mpc.model import denormalize_action, load_model_params
from lsy_drone_racing.control.ac_mpc.networks import build_actor
from lsy_drone_racing.control.ac_mpc.observation import mpc_state, policy_observation
from lsy_drone_racing.control.ac_mpc.ppo import RunningStats

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from jax import Array

PARAMS_FILE = "policy.msgpack"
META_FILE = "meta.json"


def save(
    directory: Path,
    params: dict,
    obs_stats: RunningStats,
    meta: dict[str, Any],
    reward_stats: RunningStats | None = None,
) -> None:
    """Write a checkpoint, replacing the files atomically.

    Args:
        directory: Checkpoint directory (created if missing).
        params: Network parameters {"actor", "critic", "log_std"}.
        obs_stats: Observation statistics.
        meta: Settings needed to rebuild the policy (mode, horizon, dt, drone, ...) and progress.
        reward_stats: Statistics of the discounted return, to continue training (optional).
    """
    directory.mkdir(parents=True, exist_ok=True)
    tree = {
        "params": params,
        "obs_mean": obs_stats.mean,
        "obs_var": obs_stats.var,
        "obs_count": obs_stats.count,
    }
    if reward_stats is not None:
        tree |= {"reward_var": reward_stats.var, "reward_count": reward_stats.count}
    tree = jax.tree.map(np.asarray, jax.device_get(tree))
    for name, content in (
        (PARAMS_FILE, serialization.msgpack_serialize(tree)),
        (META_FILE, json.dumps(meta, indent=2).encode()),
    ):
        tmp = directory / f"{name}.tmp"
        tmp.write_bytes(content)
        tmp.replace(directory / name)


def load(directory: Path) -> tuple[dict, dict[str, Any]]:
    """Read a checkpoint.

    Args:
        directory: Checkpoint directory.

    Returns:
        The tree {"params", "obs_mean", "obs_var"} and the settings.
    """
    tree = serialization.msgpack_restore((directory / PARAMS_FILE).read_bytes())
    meta = json.loads((directory / META_FILE).read_text())
    return tree, meta


def load_policy(directory: Path) -> tuple[Callable[[dict[str, Array]], Array], dict[str, Any]]:
    """A saved policy's mean action as a pure JAX function of one drone's env observation.

    Args:
        directory: Checkpoint directory.

    Returns:
        `act(drone_obs)`, which maps one drone's observation (no drone axis) to the action
        [roll, pitch, yaw, thrust] clipped to the action limits, and the checkpoint's settings.
    """
    tree, meta = load(directory)
    model = load_model_params(meta["drone"])
    _, actor_mean = build_actor(meta["mode"], meta["horizon"], model, meta["dt"])
    actor_params = tree["params"]["actor"]
    stats = RunningStats(jnp.asarray(tree["obs_mean"]), jnp.asarray(tree["obs_var"]), 1.0)

    def act(drone_obs: dict[str, Array]) -> Array:
        features = stats.normalize(policy_observation(drone_obs))
        mean = actor_mean(actor_params, features, mpc_state(drone_obs))
        return denormalize_action(mean, model)

    return act, meta
