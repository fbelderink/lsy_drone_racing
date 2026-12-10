"""Save and load trained policies: network parameters, observation statistics and settings."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import jax
import numpy as np
from flax import serialization

if TYPE_CHECKING:
    from pathlib import Path

    from lsy_drone_racing.control.ac_mpc.ppo import RunningStats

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
