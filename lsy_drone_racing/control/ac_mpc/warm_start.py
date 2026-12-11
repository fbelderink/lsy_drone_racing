"""Warm start of an AC-MPC actor from a trained one with a different MPC horizon.

The cost map's output layer has one block of 2 * TAU_DIM outputs per MPC stage, so its size
depends on the horizon. The hidden layers, the critic and the exploration noise are copied. The
output layer is stretched: the new stages take the trained stages' weights, and stages beyond the
trained horizon repeat its last stage. Since that alone does not reproduce the trained policy's
actions, `fit_output_layer` then fits the output layer to them on states the trained policy flies.

A recurrent policy (`ppo_recurrent.py`) with the same horizon starts from a trained AC-MPC policy
with `recurrent_params_from`: actor, critic and exploration noise are copied, the opponent networks
keep their random initialization, and their layers into the actor and critic start at zero, so that
the recurrent policy flies exactly like the trained one. If the recurrent policy has a layer for the
own observation ("own"), it is copied from a trained policy that has one, else it starts as a
pass-through of the observation.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import optax

from lsy_drone_racing.control.ac_mpc.model import denormalize_action
from lsy_drone_racing.control.ac_mpc.networks import HIDDEN, TAU_DIM
from lsy_drone_racing.control.ac_mpc.ppo import OBS_CLIP

if TYPE_CHECKING:
    from collections.abc import Callable

    from jax import Array

    from lsy_drone_racing.control.ac_mpc.env import EnvState, TrainEnv
    from lsy_drone_racing.control.ac_mpc.model import ModelParams
    from lsy_drone_racing.control.ac_mpc.ppo import RunningStats

FIRST_LAYER = "Dense_0"  # Name of the MLP's first hidden layer in flax's parameter tree

OUTPUT_LAYER = f"Dense_{len(HIDDEN)}"  # Name of the MLP's output layer in flax's parameter tree


def stretch_stages(x: Array, old_horizon: int, new_horizon: int) -> Array:
    """Stretch per-stage outputs along the last axis to another horizon.

    Args:
        x: Array whose last axis holds old_horizon blocks of 2 * TAU_DIM values.
        old_horizon: Number of stages in x.
        new_horizon: Number of stages of the result.

    Returns:
        The array with new_horizon blocks; block t is old block min(t, old_horizon - 1).
    """
    blocks = x.reshape(*x.shape[:-1], old_horizon, 2 * TAU_DIM)
    index = jnp.minimum(jnp.arange(new_horizon), old_horizon - 1)
    return blocks[..., index, :].reshape(*x.shape[:-1], new_horizon * 2 * TAU_DIM)


def warm_start_params(saved: dict, old_horizon: int, new_horizon: int) -> dict:
    """Parameters for a new horizon from trained AC-MPC parameters.

    Args:
        saved: Trained parameters {"actor", "critic", "log_std"} of an AC-MPC policy.
        old_horizon: Horizon of the trained policy.
        new_horizon: Horizon of the new policy.

    Returns:
        The parameters with the stretched output layer.
    """
    mlp = dict(saved["actor"]["params"]["MLP_0"])
    output = mlp[OUTPUT_LAYER]
    mlp[OUTPUT_LAYER] = {
        "kernel": stretch_stages(jnp.asarray(output["kernel"]), old_horizon, new_horizon),
        "bias": stretch_stages(jnp.asarray(output["bias"]), old_horizon, new_horizon),
    }
    actor = {"params": {"MLP_0": mlp}}
    return jax.tree.map(jnp.asarray, saved | {"actor": actor})


def param_groups(params: dict) -> tuple[dict, dict]:
    """Parameter groups for separate learning rates (see `ppo.Schedule`).

    Args:
        params: Parameters {"actor", "critic", "log_std"}.

    Returns:
        Two trees with the structure of params: 1.0 for the actor and the exploration noise (else
        0.0), and 1.0 for the actor's hidden layers, which come from the trained policy.
    """
    is_actor = jax.tree.map(lambda _: 0.0, params)
    is_actor["actor"] = jax.tree.map(lambda _: 1.0, params["actor"])
    is_actor["log_std"] = jnp.ones_like(params["log_std"])
    is_kept = jax.tree.map(lambda _: 0.0, params)
    mlp = is_kept["actor"]["params"]["MLP_0"]
    for name in mlp:
        if name != OUTPUT_LAYER:
            mlp[name] = jax.tree.map(lambda _: 1.0, mlp[name])
    return is_actor, is_kept


def collect_states(
    env: TrainEnv,
    policy_mean: Callable[[dict, Array, Array], Array],
    model: ModelParams,
    params: dict,
    obs_stats: RunningStats,
    n_steps: int,
) -> tuple[Array, Array, Array]:
    """Fly a policy's mean in the training env and record its states and actions.

    Jit with `env`, `policy_mean`, `model` and `n_steps` bound.

    Args:
        env: Training environment.
        policy_mean: `mean(params, obs, mpc_state)` of a batch, in normalized action space.
        model: Model parameters (action limits).
        params: Network parameters of the policy.
        obs_stats: Observation statistics of the policy.
        n_steps: Env steps.

    Returns:
        Normalized observations, MPC states and the policy's mean actions, each with leading
        shape (n_steps * n_agents,).
    """

    def step(state: EnvState, _: None) -> tuple[EnvState, tuple]:
        obs, mpc_state = env.observe(state)
        obs = obs_stats.normalize(obs)
        mean = policy_mean(params, obs, mpc_state)
        state, _, _ = env.step(state, denormalize_action(mean, model))
        return state, (obs, mpc_state, mean)

    _, data = jax.lax.scan(step, env.reset(), None, length=n_steps)
    return jax.tree.map(lambda x: x.reshape(-1, *x.shape[2:]), data)


def fit_output_layer(
    actor_mean: Callable[[dict, Array, Array], Array],
    params: dict,
    data: tuple[Array, Array, Array],
    key: Array,
    n_iters: int = 2000,
    batch_size: int = 4096,
    lr: float = 1e-3,
) -> tuple[dict, Array]:
    """Fit the actor's output layer so that the policy reproduces recorded actions.

    Only the output layer changes; the loss is the mean squared error of the policy mean.

    Args:
        actor_mean: `mean(actor_params, obs, mpc_state)` of the new policy for one observation.
        params: Network parameters {"actor", ...} of the new policy.
        data: Normalized observations, MPC states and target actions from `collect_states`.
        key: Random key for the minibatches.
        n_iters: Gradient steps.
        batch_size: Samples per gradient step.
        lr: Adam learning rate.

    Returns:
        The parameters with the fitted output layer and the loss of every step.
    """
    mlp = params["actor"]["params"]["MLP_0"]
    batched = jax.vmap(actor_mean, in_axes=(None, 0, 0))

    def loss(output: dict, obs: Array, mpc_state: Array, target: Array) -> Array:
        actor = {"params": {"MLP_0": mlp | {OUTPUT_LAYER: output}}}
        return ((batched(actor, obs, mpc_state) - target) ** 2).mean()

    tx = optax.adam(lr)

    def step(carry: tuple, key: Array) -> tuple[tuple, Array]:
        output, opt_state = carry
        index = jax.random.randint(key, (batch_size,), 0, data[0].shape[0])
        value, grads = jax.value_and_grad(loss)(output, *(x[index] for x in data))
        updates, opt_state = tx.update(grads, opt_state)
        return (optax.apply_updates(output, updates), opt_state), value

    output = mlp[OUTPUT_LAYER]
    (output, _), losses = jax.lax.scan(
        step, (output, tx.init(output)), jax.random.split(key, n_iters)
    )
    actor = {"params": {"MLP_0": mlp | {OUTPUT_LAYER: output}}}
    return params | {"actor": actor}, losses


def recurrent_params_from(saved: dict, fresh: dict) -> dict:
    """Recurrent policy parameters that take over a trained AC-MPC policy's parameters.

    Args:
        saved: Trained parameters {"actor", "critic", "log_std"} of an AC-MPC policy with the
            recurrent policy's horizon.
        fresh: Initialized recurrent parameters {"actor", "critic", "opponent", "log_std"}.

    Returns:
        The fresh parameters with the trained actor and critic MLPs and log standard deviation,
        the own layers (if any) copied or set up by `pass_through`, and zero weights from the
        opponent networks into the actor and critic.

    Raises:
        ValueError: If the trained policy has an own layer of another size, or one the recurrent
            policy lacks.
    """
    params = jax.tree.map(lambda x: x, fresh)  # Copy of the tree structure
    for net in ("actor", "critic"):
        layers = params[net]["params"]
        trained = saved[net]["params"]
        mlp = jax.tree.map(jnp.asarray, trained["MLP_0"])
        if "own" in trained:
            own = jax.tree.map(jnp.asarray, trained["own"])
            if "own" not in layers or own["kernel"].shape != layers["own"]["kernel"].shape:
                raise ValueError("The recurrent policy needs the trained policy's own layer")
            layers["own"] = own
        elif "own" in layers:
            layers["own"], first = pass_through(layers["own"], mlp[FIRST_LAYER])
            mlp = mlp | {FIRST_LAYER: first}
        layers["MLP_0"] = mlp
        layers["opponent"] = jax.tree.map(jnp.zeros_like, layers["opponent"])
    params["log_std"] = jnp.asarray(saved["log_std"])
    return params


def pass_through(own: dict, first: dict) -> tuple[dict, dict]:
    """Own layer and first hidden layer that together compute the trained first layer exactly.

    The first n_obs units of the own layer copy one observation each, shifted by `OBS_CLIP` so that
    the ReLU never cuts (normalized observations are clipped to +-OBS_CLIP); the first hidden layer
    takes the trained weights for them and subtracts the shift in its bias. The other units of the
    own layer keep their random weights, but start with zero weights into the first hidden layer.

    Args:
        own: Fresh parameters of the own layer {"kernel" (n_obs, width), "bias" (width,)}.
        first: Trained parameters of the first hidden layer {"kernel" (n_obs, n_hidden), "bias"}.

    Returns:
        The own layer's and the first hidden layer's parameters.

    Raises:
        ValueError: If the own layer is narrower than the observation.
    """
    n_obs, width = own["kernel"].shape
    if width < n_obs:
        raise ValueError(f"An own layer of {width} units cannot pass {n_obs} observations through")
    kernel = own["kernel"].at[:, :n_obs].set(jnp.eye(n_obs))
    bias = own["bias"].at[:n_obs].set(OBS_CLIP)
    weights = jnp.zeros((width, first["kernel"].shape[1])).at[:n_obs].set(first["kernel"])
    first_bias = first["bias"] - OBS_CLIP * first["kernel"].sum(axis=0)
    return {"kernel": kernel, "bias": bias}, {"kernel": weights, "bias": first_bias}


def recurrent_param_groups(params: dict, own_copied: bool = False) -> tuple[dict, dict]:
    """Parameter groups that hold the parameters taken over from a trained policy fixed.

    For `ppo.Schedule`: no parameter belongs to the actor group, and the copied ones (actor and
    critic MLPs, log standard deviation, and the own layers if copied) to the kept group, whose
    learning rate `kept_scale` scales; the opponent networks, their layers into actor and critic,
    and own layers set up as a pass-through always train.

    Args:
        params: Recurrent parameters {"actor", "critic", "opponent", "log_std"}.
        own_copied: Whether the own layers were copied from the trained policy.

    Returns:
        Trees with the structure of params: all 0.0, and 1.0 for the copied parameters.
    """
    is_actor = jax.tree.map(lambda _: 0.0, params)
    is_kept = jax.tree.map(lambda _: 0.0, params)
    kept = ("MLP_0", "own") if own_copied else ("MLP_0",)
    for net in ("actor", "critic"):
        layers = is_kept[net]["params"]
        for name in kept:
            if name in layers:
                layers[name] = jax.tree.map(lambda _: 1.0, layers[name])
    is_kept["log_std"] = jnp.ones_like(params["log_std"])
    return is_actor, is_kept
