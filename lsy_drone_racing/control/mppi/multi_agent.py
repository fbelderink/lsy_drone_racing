"""Costs and predictions for planning against another drone, see `MultiAgentMPPI`.

Each drone's rollouts are scored against the other drone's plan from the last step, `OtherPlan`:
the softmin-weighted mean of its rollouts' positions over time, or a constant-velocity guess. On
top of the racing cost (`tracked_cost`) come two terms (`interaction_cost`):

- relative progress, the progress of the rollout minus that of the other drone's plan, both
  measured along this drone's path window;
- collision, a smooth barrier around an ellipsoid at the other drone's predicted position, taller
  below it for its downwash, with a larger weight at the times this drone is behind, plus a large
  constant if the rollout touches the other drone.

The other drone's plan is fixed during an update, so its progress is the same for every sample:
the relative progress ranks the samples exactly as more weight on the own progress would.

With `multi_agent.hypotheses`, the ego is scored against several plans of the other drone
(`hypotheses_cost`): the relative progress is their mean, the collision cost their mean, worst case
or CVaR (`combine_costs`). The "blocking" hypothesis comes from `blocking_cost`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from lsy_drone_racing.control.mppi.cost import discount_weights, progress_cost

if TYPE_CHECKING:
    from jax import Array

    from lsy_drone_racing.control.mppi.config import CostConfig, MultiAgentConfig
    from lsy_drone_racing.control.mppi.cost import CheckTimes, PathGeometry


class OtherPlan(NamedTuple):
    """The other drone's predicted positions over time, as of the step that predicted them."""

    t: Array  # (T,) increasing times in seconds after that step's state
    pos: Array  # (T, 3) predicted positions
    valid: Array  # 1 if there is another drone to avoid, else 0


def mean_plan(X: Array, weights: Array, sub_dts: Array) -> OtherPlan:
    """The softmin-weighted mean of a drone's rollout positions as its predicted plan.

    Args:
        X: States of the rollouts with shape (N, S + 1, 13).
        weights: Softmin weights of the rollouts with shape (N,).
        sub_dts: Lengths (S,) of the rollouts' sub-steps.

    Returns:
        The plan at the S + 1 times of the rollouts' states.
    """
    pos = jnp.einsum("n,nsk->sk", weights, X[..., :3])
    t = jnp.concatenate((jnp.zeros(1), jnp.cumsum(sub_dts)))
    return OtherPlan(t=t, pos=pos, valid=jnp.ones(()))


def constant_velocity_plan(pos: Array, vel: Array, t: Array, valid: Array) -> OtherPlan:
    """A plan that keeps the observed velocity, at the times t (T,)."""
    return OtherPlan(t=t, pos=pos + t[:, None] * vel, valid=valid)


def plan_at(plan: OtherPlan, t: Array) -> Array:
    """Predicted positions (len(t), 3) at the times t after the plan's step, held past its end."""
    return jnp.stack([jnp.interp(t, plan.t, plan.pos[:, k]) for k in range(3)], axis=-1)


def progress_on_path(geom: PathGeometry, pos: Array) -> Array:
    """Progress in meters of positions (S, 3) on the path window: that of the nearest point.

    Unlike `track_path_step`, every position is projected onto the whole window on its own, which
    is enough for the other drone's single, smooth plan. Positions beyond the window get the
    progress of its nearest end.
    """
    dist_sq = jnp.sum(jnp.square(pos[:, None, :] - geom.points[None]), axis=-1)
    dist_sq = jnp.where(geom.distinct[None], dist_sq, jnp.inf)
    return geom.offsets[jnp.argmin(dist_sq, axis=-1)]


def interaction_cost(
    pos: Array,
    path_s: Array,
    other_pos: Array,
    other_s: Array,
    valid: Array,
    ct: CheckTimes,
    dt_control: float,
    cc: CostConfig,
    mc: MultiAgentConfig,
) -> Array:
    """Relative progress and collision cost of one rollout against the other drone's plan.

    Args:
        pos: The initial position and the positions at the check times with shape (S + 1, 3).
        path_s: Progress (S,) of the rollout at the check times, relative to the drone's.
        other_pos: The other drone's predicted positions (S, 3) at the check times.
        other_s: Their progress (S,) on this drone's path window, relative to this drone's.
        valid: 1 if there is another drone, else 0 (no cost).
        ct: The check times.
        dt_control: Control period in seconds.
        cc: The racing cost's parameters, for its discounts.
        mc: Parameters of the multi-agent terms.

    Returns:
        The scalar cost.
    """
    rel, collision = interaction_terms(pos, path_s, other_pos, other_s, ct, dt_control, cc, mc)
    return valid * (rel + collision)


def interaction_terms(
    pos: Array,
    path_s: Array,
    other_pos: Array,
    other_s: Array,
    ct: CheckTimes,
    dt_control: float,
    cc: CostConfig,
    mc: MultiAgentConfig,
) -> tuple[Array, Array]:
    """The weighted relative progress and collision cost of `interaction_cost`, separately."""
    # Relative progress: the own progress minus the other's, with the progress discount
    w_progress = discount_weights(ct.t, cc.progress_tau)
    rel = progress_cost(path_s, w_progress) - progress_cost(other_s - other_s[0], w_progress)

    d = pos[1:] - other_pos
    grow = mc.radius_growth * ct.t
    r_xy = mc.radius_xy + grow
    r_z = jnp.where(d[:, 2] < 0, mc.radius_down, mc.radius_up) + grow
    rho = jnp.sqrt(jnp.sum(jnp.square(d[:, :2]), axis=-1) / r_xy**2 + d[:, 2] ** 2 / r_z**2 + 1e-12)
    barrier = jnp.maximum(1 - rho, 0.0) ** 2
    behind = path_s < other_s
    w = discount_weights(ct.t, cc.discount_tau) * ct.dt / dt_control
    w = w * jnp.where(behind, mc.behind_factor, 1.0)
    collision = jnp.sum(w * barrier)

    touching = (
        jnp.sum(jnp.square(d[:, :2]), axis=-1) / mc.contact_xy**2 + d[:, 2] ** 2 / mc.contact_z**2
    ) < 1
    contact = jnp.max(discount_weights(ct.t, cc.miss_tau) * touching)

    return (
        mc.rel_progress_weight * rel,
        mc.collision_weight * collision + mc.contact_weight * contact,
    )


def combine_costs(costs: Array, mode: str, alpha: float, weights: Array | None = None) -> Array:
    """Combine the costs (K,) of the hypotheses into one.

    Args:
        costs: The cost under every hypothesis.
        mode: "mean", "max" or "cvar", the mean over the worst `alpha` share of the probability. A
            hypothesis on the border of that share counts with the part inside it.
        alpha: Share of "cvar" in (0, 1].
        weights: Probabilities (K,) of the hypotheses, equal if None. "max" ignores them.

    Returns:
        The scalar cost.
    """
    if weights is None:
        weights = jnp.full(costs.shape[0], 1.0 / costs.shape[0])
    if mode == "mean":
        return jnp.sum(weights * costs)
    if mode == "max":
        return jnp.max(costs)
    if mode != "cvar":
        raise ValueError(f"Unknown way of combining the hypotheses {mode!r}")
    order = jnp.argsort(-costs)  # worst first
    p = weights[order]
    share = jnp.clip(alpha - (jnp.cumsum(p) - p), 0.0, p)
    return jnp.sum(share * costs[order]) / alpha


def hypothesis_weights(error_sq: np.ndarray, sigma: float, floor: float) -> np.ndarray:
    """Probabilities of the hypotheses from their squared prediction errors in m^2.

    Args:
        error_sq: Squared error (K,) of every hypothesis.
        sigma: Width in meters of the Gaussian likelihood of an error.
        floor: Smallest probability of a hypothesis, at most 1 / K.

    Returns:
        The probabilities (K,), which sum to 1.
    """
    log_p = -np.asarray(error_sq, dtype=np.float64) / (2 * sigma**2)
    p = np.exp(log_p - log_p.max())
    p /= p.sum()
    return (floor + (1 - len(p) * floor) * p).astype(np.float32)


def hypotheses_cost(
    pos: Array,
    path_s: Array,
    other_pos: Array,
    other_s: Array,
    valid: Array,
    ct: CheckTimes,
    dt_control: float,
    cc: CostConfig,
    mc: MultiAgentConfig,
    weights: Array | None = None,
) -> Array:
    """`interaction_cost` of one rollout against K hypotheses of the other drone's plan.

    Args:
        pos: The initial position and the positions at the check times with shape (S + 1, 3).
        path_s: Progress (S,) of the rollout at the check times.
        other_pos: Positions (K, S, 3) of every hypothesis at the check times.
        other_s: Their progress (K, S) on this drone's path window.
        valid: 1 if there is another drone, else 0 (no cost).
        ct: The check times.
        dt_control: Control period in seconds.
        cc: The racing cost's parameters, for its discounts.
        mc: Parameters of the multi-agent terms.
        weights: Probabilities (K,) of the hypotheses, equal if None.

    Returns:
        The scalar cost: mean relative progress plus the combined collision cost.
    """
    if weights is None:
        weights = jnp.full(other_pos.shape[0], 1.0 / other_pos.shape[0])
    rel, collision = jax.vmap(
        lambda p, s: interaction_terms(pos, path_s, p, s, ct, dt_control, cc, mc)
    )(other_pos, other_s)
    combined = combine_costs(collision, mc.combine, mc.cvar_alpha, weights)
    return valid * (jnp.sum(weights * rel) + combined)


def blocking_cost(
    pos: Array, line: Array, ct: CheckTimes, dt_control: float, cc: CostConfig, mc: MultiAgentConfig
) -> Array:
    """Cost of a blocking drone's rollout for staying off the other drone's predicted line.

    The line is the other drone's predicted path in space, whenever it gets to a point of it.

    Args:
        pos: The initial position and the positions at the check times with shape (S + 1, 3).
        line: Positions (T, 3) of the other drone's plan.
        ct: The check times.
        dt_control: Control period in seconds.
        cc: The racing cost's parameters, for its discounts.
        mc: Parameters of the multi-agent terms.

    Returns:
        The scalar cost, 0 on the line.
    """
    # |p - l|^2 expanded into a matrix product: as a reduction over the differences, XLA needs
    # minutes to compile the step with 3 hypotheses on the GPU
    p = pos[1:]
    cross = p @ line.T
    dist_sq = jnp.sum(p**2, axis=-1)[:, None] - 2 * cross + jnp.sum(line**2, axis=-1)[None]
    dist_sq = jnp.maximum(jnp.min(dist_sq, axis=-1), 0.0)
    off = 1 - jnp.exp(-dist_sq / (2 * mc.block_radius**2))
    w = discount_weights(ct.t, cc.discount_tau) * ct.dt / dt_control
    return mc.block_weight * jnp.sum(w * off)
