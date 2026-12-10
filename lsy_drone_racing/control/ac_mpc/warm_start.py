"""Warm start of an AC-MPC actor from a trained one with a different MPC horizon.

The cost map's output layer has one block of 2 * TAU_DIM outputs per MPC stage, so its size
depends on the horizon. The hidden layers, the critic and the exploration noise are copied. The
output layer is stretched: the new stages take the trained stages' weights, and stages beyond the
trained horizon repeat its last stage, so that the new policy starts close to the trained one.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp

from lsy_drone_racing.control.ac_mpc.networks import HIDDEN, TAU_DIM

if TYPE_CHECKING:
    from jax import Array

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


def lr_scales(params: dict, kept_scale: float) -> dict:
    """Per-parameter learning-rate factors that tune the copied hidden layers more slowly.

    The actor's output layer, the critic and the exploration noise get factor 1, the actor's
    hidden layers `kept_scale`.

    Args:
        params: Parameters {"actor", "critic", "log_std"}.
        kept_scale: Factor of the actor's hidden layers, which come from the trained policy.

    Returns:
        A tree of factors with the structure of params.
    """
    scales = jax.tree.map(lambda _: 1.0, params)
    mlp = scales["actor"]["params"]["MLP_0"]
    for name in mlp:
        if name != OUTPUT_LAYER:
            mlp[name] = jax.tree.map(lambda _: kept_scale, mlp[name])
    return scales
