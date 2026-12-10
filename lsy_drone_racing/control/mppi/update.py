"""The MPPI update: weight sampled action sequences by their cost and average them.

The update is independent of the task and the model: the sampler, the rollout and the cost are
passed in as functions. The softmin temperature is adapted every step so that the weights reach
a target effective sample size (`adaptive_lambda`).
"""

from collections.abc import Callable
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from lsy_drone_racing.control.utils.types import CostFunction, RolloutFunction, SampleFunction


class MPPIInfo(NamedTuple):
    """Holds information from mppi rollouts."""

    rollouts: Any  # (N, H + 1, 13) all sampled trajectories, or the rollout function's pytree
    costs: Array  # (N, )
    weights: Array  # (N, ) softmin weights
    lam: Array  # softmin temperature
    ess: Array  # effective sample size


def mppi_update(
    key: Array,
    x0: Array,
    U_nom: Array,
    sample_fn: SampleFunction,
    cost_fn: CostFunction,
    rollout_fn: RolloutFunction,
    target_ess: float,
    averaged_fn: Callable[[Any, Any], Array] | None = None,
) -> tuple[Array, MPPIInfo]:
    """Perform one MPPI iteration.

    Samples action sequences around `U_nom`, simulates and scores them, and returns their
    softmin-weighted average. The softmin temperature is chosen every step such that the weights
    reach the target effective sample size.

    Args:
        key: JAX PRNG key.
        x0: Current state with shape (13,).
        U_nom: Nominal action sequence with shape (H, 4).
        sample_fn: Samples N action sequences around `U_nom`, see `SampleFunction`.
        cost_fn: Cost of one rollout, see `CostFunction`.
        rollout_fn: Simulates one action sequence from `x0`, see `RolloutFunction`.
        target_ess: Desired effective sample size as a fraction of N.
        averaged_fn: Takes the rollouts and the samples and returns the sequences (N, H, 4) to
            average, None for the samples themselves. Feedback sampling averages the offsets that
            were applied (`mppi/feedback.py`), where the samples are a pytree.

    Returns:
        - U_new: The updated nominal action sequence with shape (H, 4).
        - info: Rollouts, costs, weights, temperature and ESS of this update, for logging and
          visualization.
    """
    sampled_actions = sample_fn(key=key, U_nom=U_nom)
    rollouts = jax.vmap(rollout_fn, in_axes=(None, 0))(x0, sampled_actions)
    costs = jax.vmap(cost_fn)(rollouts, sampled_actions)
    averaged = sampled_actions if averaged_fn is None else averaged_fn(rollouts, sampled_actions)
    return weighted_average(rollouts, costs, averaged, target_ess)


def weighted_average(
    rollouts: Any, costs: Array, averaged: Array, target_ess: float
) -> tuple[Array, MPPIInfo]:
    """The second half of `mppi_update`: softmin weights of the costs and the weighted average.

    Args:
        rollouts: The rollouts, only passed on to the info.
        costs: Rollout costs with shape (N,).
        averaged: The sequences to average with shape (N, H, 4).
        target_ess: Desired effective sample size as a fraction of N.

    Returns:
        The weighted average (H, 4) and the info, see `mppi_update`.
    """
    lam = adaptive_lambda(costs, target_ess)
    weights = jax.nn.softmax(-costs / lam)
    # effective sample size (ESS) for debugging and logging
    ess = 1 / jnp.sum(weights**2)
    U_new = jnp.sum(weights[:, None, None] * averaged, axis=0)
    return U_new, MPPIInfo(rollouts, costs, weights, lam, ess)


def weighted_averages(
    rollouts: list, costs: list[Array], averaged: list[Array], target_ess: float
) -> list[tuple[Array, MPPIInfo]]:
    """`weighted_average` of several drones, with one bisection for all their temperatures.

    The bisection is a sequential loop; one loop for all drones costs as much as one for a drone.
    """
    lams = adaptive_lambdas(costs, target_ess)
    results = []
    for r, c, avg, lam in zip(rollouts, costs, averaged, lams):
        weights = jax.nn.softmax(-c / lam)
        ess = 1 / jnp.sum(weights**2)
        U_new = jnp.sum(weights[:, None, None] * avg, axis=0)
        results.append((U_new, MPPIInfo(r, c, weights, lam, ess)))
    return results


def adaptive_lambdas(costs: list[Array], target_ess: float, n_iter: int = 30) -> list[Array]:
    """`adaptive_lambda` of several cost vectors (of any lengths) in one bisection loop."""
    costs = [c - jnp.min(c) for c in costs]
    targets = [target_ess * c.shape[0] for c in costs]

    def ess(c: Array, log_lam: Array) -> Array:
        weights = jax.nn.softmax(-c / jnp.exp(log_lam))
        return 1 / jnp.sum(weights**2)

    def bisect(_, bounds: tuple) -> tuple:
        new = []
        for c, target, (lo, hi) in zip(costs, targets, bounds):
            mid = 0.5 * (lo + hi)
            too_peaked = ess(c, mid) < target
            new.append((jnp.where(too_peaked, mid, lo), jnp.where(too_peaked, hi, mid)))
        return tuple(new)

    init = tuple((jnp.log(1e-6), jnp.log(1e6)) for _ in costs)
    bounds = jax.lax.fori_loop(0, n_iter, bisect, init)
    return [jnp.exp(0.5 * (lo + hi)) for lo, hi in bounds]


def adaptive_lambda(costs: Array, target_ess: float, n_iter: int = 30) -> Array:
    """Find the softmin temperature at which the weights reach a target effective sample size.

    The ESS grows monotonically with the temperature, so it is found by bisection in log-space.

    Args:
        costs: Rollout costs with shape (n_samples,).
        target_ess: Desired effective sample size as a fraction of n_samples, in (0, 1].
        n_iter: Number of bisection steps.

    Returns:
        The temperature lambda.
    """
    costs = costs - jnp.min(costs)
    target = target_ess * costs.shape[0]

    def ess(log_lam: Array) -> Array:
        weights = jax.nn.softmax(-costs / jnp.exp(log_lam))
        return 1 / jnp.sum(weights**2)

    def bisect(_, bounds: tuple[Array, Array]) -> Array:
        lo, hi = bounds
        mid = 0.5 * (lo + hi)
        too_peaked = ess(mid) < target
        return jnp.where(too_peaked, mid, lo), jnp.where(too_peaked, hi, mid)

    lo, hi = jax.lax.fori_loop(0, n_iter, bisect, (jnp.log(1e-6), jnp.log(1e6)))
    return jnp.exp(0.5 * (lo + hi))
