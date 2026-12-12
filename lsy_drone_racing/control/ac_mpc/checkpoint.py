"""Save and load trained policies: network parameters, observation statistics and settings.

Recurrent policies (meta `mode` "mpc_lstm", `ppo_recurrent.py`) also store the opponent input
statistics and the parameters of the actor's and the critic's opponent network; their layers are in
the meta (`networks.RecurrentArch`). The first recurrent policies had one LSTM shared by actor and
critic (`params["lstm"]`): `load` gives it to both, which computes the same.

The meta's `dynamics` names the prediction model of the policy's MPC; checkpoints without it use
so_rpy.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np
from flax import serialization

from lsy_drone_racing.control.ac_mpc.model import (
    SO_RPY,
    cap_thrust,
    denormalize_action,
    load_model_params,
)
from lsy_drone_racing.control.ac_mpc.networks import (
    Carry,
    OpponentNet,
    RecurrentArch,
    build_actor,
    build_recurrent_actor,
    initial_carry,
)
from lsy_drone_racing.control.ac_mpc.observation import mpc_state, policy_observation
from lsy_drone_racing.control.ac_mpc.opponent_obs import opponent_input
from lsy_drone_racing.control.ac_mpc.ppo import RunningStats

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from jax import Array

PARAMS_FILE = "policy.msgpack"
META_FILE = "meta.json"
RECURRENT_MODE = "mpc_lstm"


def save(
    directory: Path,
    params: dict,
    obs_stats: RunningStats,
    meta: dict[str, Any],
    reward_stats: RunningStats | None = None,
    opp_stats: RunningStats | None = None,
) -> None:
    """Write a checkpoint, replacing the files atomically.

    Args:
        directory: Checkpoint directory (created if missing).
        params: Network parameters {"actor", "critic", "log_std"}.
        obs_stats: Observation statistics.
        meta: Settings needed to rebuild the policy (mode, horizon, dt, drone, ...) and progress.
        reward_stats: Statistics of the discounted return, to continue training (optional).
        opp_stats: Opponent input statistics of a recurrent policy (optional).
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
    if opp_stats is not None:
        tree |= {"opp_mean": opp_stats.mean, "opp_var": opp_stats.var, "opp_count": opp_stats.count}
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
        The tree {"params", "obs_mean", "obs_var"} and the settings. A recurrent policy's shared
        opponent LSTM is returned as the actor's and the critic's opponent network.
    """
    tree = serialization.msgpack_restore((directory / PARAMS_FILE).read_bytes())
    meta = json.loads((directory / META_FILE).read_text())
    if meta["mode"] == RECURRENT_MODE and "lstm" in tree["params"]:
        shared = tree["params"].pop("lstm")
        tree["params"]["opponent"] = {"actor": shared, "critic": shared}
    return tree, meta


def dynamics(meta: dict[str, Any]) -> str:
    """The prediction model of a checkpoint's MPC: so_rpy unless its meta names another.

    Args:
        meta: The checkpoint's settings.

    Returns:
        "so_rpy" or "so_rpy_rotor_drag".
    """
    return meta.get("dynamics", SO_RPY)


def load_policy(directory: Path) -> tuple[Callable[..., Array], dict[str, Any]]:
    """A saved policy's mean action as a pure JAX function of one drone's env observation.

    Args:
        directory: Checkpoint directory.

    Returns:
        `act(drone_obs, thrust_estimate=0.0)`, which maps one drone's observation (no drone axis)
        to the action [roll, pitch, yaw, thrust] clipped to the action limits, and the
        checkpoint's settings. A rotor-drag MPC (meta `dynamics`) needs the estimate of the
        delayed thrust command (N, `model.update_thrust_estimate`); so_rpy ignores it. A policy
        trained with a thrust cap (meta `thrust_cap`) keeps it: its MPC bounds the thrust, and
        the action's thrust is clipped at the cap.
    """
    tree, meta = load(directory)
    model = load_model_params(meta["drone"], dynamics(meta))
    own_width = meta.get("own_width", 0)
    thrust_cap = meta.get("thrust_cap")
    _, actor_mean = build_actor(
        meta["mode"], meta["horizon"], model, meta["dt"], own_width, thrust_cap
    )
    actor_params = tree["params"]["actor"]
    stats = RunningStats(jnp.asarray(tree["obs_mean"]), jnp.asarray(tree["obs_var"]), 1.0)

    def act(drone_obs: dict[str, Array], thrust_estimate: Array | float = 0.0) -> Array:
        features = stats.normalize(policy_observation(drone_obs))
        state = jnp.append(mpc_state(drone_obs), thrust_estimate)
        mean = actor_mean(actor_params, features, state)
        return cap_thrust(denormalize_action(mean, model), model, thrust_cap)

    return act, meta


def load_recurrent_policy(
    directory: Path,
) -> tuple[Callable[..., tuple[Array, Carry]], Carry, dict[str, Any]]:
    """A saved recurrent policy's mean action as a pure JAX function of the two drones' state.

    Args:
        directory: Checkpoint directory of a policy trained with `ppo_recurrent.RecurrentPPO`.

    Returns:
        `act(own_obs, opp_obs, opp_active, carry) -> (action, carry)`, the actor's opponent
        network state at the start of an episode, and the checkpoint's settings. `own_obs` and
        `opp_obs` are the env observations of the own and the other drone (no drone axis),
        `opp_active` is False once the other drone is out of the race, and the action [roll,
        pitch, yaw, thrust] is clipped to the action limits. Call `act` exactly once per env
        step: it advances the opponent network.

    Raises:
        ValueError: If the checkpoint is not a recurrent policy, or its MPC is not so_rpy.
    """
    tree, meta = load(directory)
    if meta["mode"] != RECURRENT_MODE:
        raise ValueError(f"{directory} holds a {meta['mode']} policy, not {RECURRENT_MODE}")
    if dynamics(meta) != SO_RPY:
        raise ValueError(f"Recurrent policies with {dynamics(meta)} MPCs are not supported")
    model = load_model_params(meta["drone"])
    arch = RecurrentArch.from_meta(meta)
    _, actor_mean = build_recurrent_actor(meta["horizon"], model, meta["dt"], arch.own_width)
    params = tree["params"]
    stats = RunningStats(jnp.asarray(tree["obs_mean"]), jnp.asarray(tree["obs_var"]), 1.0)
    opp_stats = RunningStats(jnp.asarray(tree["opp_mean"]), jnp.asarray(tree["opp_var"]), 1.0)
    opponent = OpponentNet(arch.kind, arch.width)

    def act(
        own_obs: dict[str, Array], opp_obs: dict[str, Array], opp_active: Array, carry: Carry
    ) -> tuple[Array, Carry]:
        opp_input = opp_stats.normalize(opponent_input(own_obs, opp_obs))
        carry, h = opponent.apply(params["opponent"]["actor"], carry, opp_input)
        h = h * jnp.asarray(opp_active, dtype=jnp.float32)
        features = stats.normalize(policy_observation(own_obs))
        mean = actor_mean(params["actor"], features, h, mpc_state(own_obs))
        return denormalize_action(mean, model), carry

    return act, initial_carry(arch), meta
