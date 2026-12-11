"""Imitation of a trained AC-MPC policy by a network of another shape, before PPO.

A trained policy (the teacher) flies the training env with a little noise on its actions, so that
the recorded states also cover small deviations from its own path. The new network then learns, by
supervised regression, the teacher's mean actions (actor) and values (critic) on those states.
Both share the teacher's observation statistics.

Two starts (`ImitationMode`):
- "full": all layers of the new actor and critic start random and are fitted.
- "front": the layers before the MLP's second hidden layer (the own layer and the first hidden
  layer) start random and are fitted; the later layers are copied from the teacher and stay fixed.
"""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Literal, NamedTuple

import jax
import jax.numpy as jnp
import optax

from lsy_drone_racing.control.ac_mpc.model import denormalize_action
from lsy_drone_racing.control.ac_mpc.networks import Critic

if TYPE_CHECKING:
    from collections.abc import Callable

    from jax import Array

    from lsy_drone_racing.control.ac_mpc.env import EnvState, TrainEnv
    from lsy_drone_racing.control.ac_mpc.model import ModelParams
    from lsy_drone_racing.control.ac_mpc.ppo import RunningStats

logger = logging.getLogger(__name__)
ImitationMode = Literal["full", "front"]
# MLP layers fitted in "front" mode, besides the own layer; the later ones are copied
FITTED_LAYERS = ("Dense_0",)
RECORD_STEPS = 500  # Env steps the teacher flies to record the states
ACTION_NOISE = 0.1  # Standard deviation of the noise on the teacher's normalized actions
BATCH_SIZE = 4096
LEARNING_RATE = 1e-3
CHUNK_ITERS = 500  # Gradient steps between checks of the time budget and the stop criterion
STOP_ACTION_RMSE = 0.01  # Stop once the actions match the teacher's this closely (normalized)


class Demonstrations(NamedTuple):
    """The teacher's states and outputs, each with leading shape (n_samples,)."""

    obs: Array  # Normalized observations (n, n_obs)
    mpc_state: Array  # (n, 12)
    action: Array  # The teacher's mean actions, normalized (n, 4)
    value: Array  # The teacher's values (n,)


def record_demonstrations(
    env: TrainEnv,
    teacher_mean: Callable[[dict, Array, Array], Array],
    model: ModelParams,
    params: dict,
    obs_stats: RunningStats,
    key: Array,
    n_steps: int = RECORD_STEPS,
    noise: float = ACTION_NOISE,
) -> Demonstrations:
    """Fly the teacher with noisy actions and record its states, mean actions and values.

    Jit with `env`, `teacher_mean`, `model`, `n_steps` and `noise` bound.

    Args:
        env: Training environment.
        teacher_mean: `mean(actor_params, obs, mpc_state)` of the teacher for one observation.
        model: Model parameters (action limits).
        params: The teacher's parameters {"actor", "critic", ...}.
        obs_stats: The teacher's observation statistics.
        key: Random key of the action noise.
        n_steps: Env steps.
        noise: Standard deviation of the noise on the normalized actions.

    Returns:
        The demonstrations, n_steps * n_agents samples.
    """
    critic = Critic()

    def step(state: EnvState, key: Array) -> tuple[EnvState, tuple]:
        obs, mpc_state = env.observe(state)
        obs = obs_stats.normalize(obs)
        mean = jax.vmap(teacher_mean, in_axes=(None, 0, 0))(params["actor"], obs, mpc_state)
        value = jax.vmap(critic.apply, in_axes=(None, 0))(params["critic"], obs)
        action = mean + noise * jax.random.normal(key, mean.shape)
        state, _, _ = env.step(state, denormalize_action(action, model))
        return state, Demonstrations(obs, mpc_state, mean, value)

    _, data = jax.lax.scan(step, env.reset(), jax.random.split(key, n_steps))
    return jax.tree.map(lambda x: x.reshape(-1, *x.shape[2:]), data)


def start_params(fresh: dict, teacher: dict, mode: ImitationMode) -> tuple[dict, dict]:
    """Initial parameters of the new network and which of them are fitted.

    Args:
        fresh: Randomly initialized parameters {"actor", "critic", "log_std"} of the new network.
        teacher: The teacher's parameters {"actor", "critic", "log_std"}.
        mode: "full" or "front", see the module docstring.

    Returns:
        The parameters (with the teacher's exploration noise) and a tree of the same structure
        with 1.0 for fitted and 0.0 for fixed parameters.
    """
    params = jax.tree.map(lambda x: x, fresh)  # Copy of the tree structure
    params["log_std"] = jnp.asarray(teacher["log_std"])
    fitted = jax.tree.map(lambda _: 1.0, params)
    fitted["log_std"] = jnp.zeros_like(params["log_std"])
    if mode == "front":
        for net in ("actor", "critic"):
            mlp = params[net]["params"]["MLP_0"]
            for name, layer in teacher[net]["params"]["MLP_0"].items():
                if name not in FITTED_LAYERS:
                    mlp[name] = jax.tree.map(jnp.asarray, layer)
                    fitted[net]["params"]["MLP_0"][name] = jax.tree.map(lambda _: 0.0, layer)
    return params, fitted


def imitation_loss(
    params: dict,
    actor_mean: Callable[[dict, Array, Array], Array],
    critic: Critic,
    batch: Demonstrations,
    value_scale: Array,
) -> tuple[Array, tuple[Array, Array]]:
    """Squared errors of the new network's actions and values against the teacher's.

    Args:
        params: Parameters {"actor", "critic", ...} of the new network.
        actor_mean: `mean(actor_params, obs, mpc_state)` of the new network for one observation.
        critic: The new critic module.
        batch: Demonstrations.
        value_scale: Variance of the teacher's values, which normalizes the value error.

    Returns:
        The loss and its parts: the action and the value mean squared errors (unnormalized).
    """
    mean = jax.vmap(actor_mean, in_axes=(None, 0, 0))(params["actor"], batch.obs, batch.mpc_state)
    value = jax.vmap(critic.apply, in_axes=(None, 0))(params["critic"], batch.obs)
    action_mse = ((mean - batch.action) ** 2).mean()
    value_mse = ((value - batch.value) ** 2).mean()
    return action_mse + value_mse / value_scale, (action_mse, value_mse)


def fit(
    params: dict,
    fitted: dict,
    actor_mean: Callable[[dict, Array, Array], Array],
    critic: Critic,
    data: Demonstrations,
    key: Array,
    minutes: float,
) -> dict:
    """Fit the new network to the demonstrations until it matches or the time is up.

    Fits in rounds of `CHUNK_ITERS` gradient steps, at least one.

    Args:
        params: Initial parameters (`start_params`).
        fitted: 1.0 for parameters to fit, 0.0 for fixed ones.
        actor_mean: `mean(actor_params, obs, mpc_state)` of the new network for one observation.
        critic: The new critic module.
        data: Demonstrations.
        key: Random key of the minibatches.
        minutes: Time budget, including compilation.

    Returns:
        The fitted parameters.
    """
    tx = optax.adam(LEARNING_RATE)
    value_scale = jnp.maximum(data.value.var(), 1e-6)
    n = data.obs.shape[0]

    def step(carry: tuple, key: Array) -> tuple[tuple, tuple[Array, Array]]:
        params, opt_state = carry
        index = jax.random.randint(key, (BATCH_SIZE,), 0, n)
        batch = jax.tree.map(lambda x: x[index], data)
        grads, parts = jax.grad(imitation_loss, has_aux=True)(
            params, actor_mean, critic, batch, value_scale
        )
        grads = jax.tree.map(lambda g, f: g * f, grads, fitted)
        updates, opt_state = tx.update(grads, opt_state)
        return (optax.apply_updates(params, updates), opt_state), parts

    @jax.jit
    def chunk(carry: tuple, key: Array) -> tuple[tuple, tuple[Array, Array]]:
        carry, (action_mse, value_mse) = jax.lax.scan(
            step, carry, jax.random.split(key, CHUNK_ITERS)
        )
        return carry, (action_mse[-100:].mean(), value_mse[-100:].mean())

    start = time.monotonic()
    carry = (params, tx.init(params))
    iteration = 0
    while True:
        key, chunk_key = jax.random.split(key)
        carry, (action_mse, value_mse) = chunk(carry, chunk_key)
        iteration += CHUNK_ITERS
        action_rmse = float(jnp.sqrt(action_mse))
        logger.info(
            "imitation step %d  %.0f s  action rmse %.4f  value rmse %.3f (teacher std %.3f)",
            iteration,
            time.monotonic() - start,
            action_rmse,
            float(jnp.sqrt(value_mse)),
            float(jnp.sqrt(value_scale)),
        )
        if action_rmse < STOP_ACTION_RMSE or time.monotonic() - start > 60 * minutes:
            break
    return carry[0]
