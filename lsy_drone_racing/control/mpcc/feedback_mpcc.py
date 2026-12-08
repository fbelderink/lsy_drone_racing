"""MPCC++ with feedback sampling on non-uniform time grids.

MPCC++ (`mppi_mpcc.mppi_mpcc_update`) samples open-loop commands and a progress acceleration on a
uniform grid of 20 ms steps. Here, as in `mppi/feedback.py`, the commands are offsets around a
tracking controller that runs inside every rollout, and the horizon spans 1 to 3 s on the
non-uniform grids of `mppi/dynamics.geometric_steps`. The tracking controller pursues the sample's
own progress:

1. The progress theta is rolled out from the sampled progress accelerations first. It does not
   depend on the drone.
2. The drone is rolled out with u = clip(m * pi(x, ref) + D_k), where pi
   (`mppi/feedback.tracking_action`) pursues the path point `lookahead` meters ahead of theta, with
   the progress speed v_theta along the path, plus a correction of the drone's lag behind theta,
   as its velocity reference.

The noise explores deviations from the path, the progress chooses the speed, and the MPCC++ cost
judges both. Both rollouts run on sub-steps of at most `grid.substep`, at which the cost is
evaluated. Every term of a sub-step is weighted by the sub-step's length relative to the control
period, so that the weights keep their meaning on the fine steps at the start, and discounted by
exp(-t / discount_tau).

The update averages the offsets that were applied (`ProgressFeedbackRollout.offsets`, see
`mppi/feedback.py`) and the progress accelerations that took effect.
"""

from __future__ import annotations

import dataclasses
from functools import partial
from typing import TYPE_CHECKING, Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from crazyflow.dynamics import Dynamics, load_params
from scipy.spatial.transform import Rotation as R

from lsy_drone_racing.control.mpcc.corridor import tunnel_barrier, tunnel_frame
from lsy_drone_racing.control.mpcc.cost import contouring_errors, progress_step
from lsy_drone_racing.control.mpcc.cost_pp import progress_speed_weight
from lsy_drone_racing.control.mpcc.mppi_mpcc import (
    MPPIMPCC,
    N_VIS_BEST,
    N_VIS_RANDOM,
    OBSTACLE_CRASH_MARGIN,
    crash_mask,
    freeze_after_crash,
    gate_crossing_events,
    missed_gate_mask,
    next_gates,
    progress_speed_cap,
)
from lsy_drone_racing.control.mpcc.path import path_lookup, profile_lookup
from lsy_drone_racing.control.mppi.dynamics import (
    TimeGrid,
    action_limits,
    build_grids,
    dynamics_step,
    geometric_steps,
    hover_thrust,
    resample_actions,
    select_grid,
)
from lsy_drone_racing.control.mppi.feedback import SubSteps, feedback_samples, tracking_action
from lsy_drone_racing.control.mppi.update import mppi_update
from lsy_drone_racing.control.mppi.visualization import RolloutPreview
from lsy_drone_racing.control.utils.collision import obstacle_clearance

if TYPE_CHECKING:
    from jax import Array
    from numpy.typing import NDArray

    from lsy_drone_racing.control.mpcc.config import (
        FeedbackMPCCPPParams,
        GridParams,
        TrackingParams,
    )
    from lsy_drone_racing.control.mpcc.cost import ProgressLimits
    from lsy_drone_racing.control.mpcc.mppi_mpcc import MPCCObjective
    from lsy_drone_racing.control.mpcc.path import ArcLengthPath
    from lsy_drone_racing.control.planner.interface import GatePathPlanner


class ProgressFeedbackRollout(NamedTuple):
    """One rollout of `progress_feedback_rollout`, S sub-steps in H grid steps."""

    X: Array  # (S + 1, 13) initial state and the states after every sub-step
    U: Array  # (S, 4) action applied in every sub-step
    offsets: Array  # (H, 4) offset from the tracking controller at the start of every grid step
    theta: Array  # (S + 1,) progress in meters
    v_theta: Array  # (S + 1,) progress speed in m/s
    dv_theta: Array  # (H,) progress acceleration in m/s^2 that took effect in every grid step


class FeedbackGrids(NamedTuple):
    """The prepared time grids, one per horizon length, see `prepare_grids`."""

    lengths: np.ndarray  # (G,) horizon lengths in seconds
    grids: TimeGrid  # stacked (G, H) grid steps
    sub_grids: TimeGrid  # stacked (G, S) sub-steps
    step: Array  # (S,) grid step every sub-step belongs to, the same for all grids
    first: Array  # (S,) whether a sub-step is the first of its grid step


def prepare_grids(params: dict, grid: GridParams, horizon: int, dt: float) -> FeedbackGrids:
    """Build the time grids of every horizon length and divide their steps into sub-steps.

    Every grid step is divided into the same number of sub-steps on all grids, enough that the
    sub-steps of the longest grid are at most `grid.substep` long. The first grid step is one
    control period and stays a single sub-step, so the plan's first state is the next control
    step's state.

    Args:
        params: Drone parameters of the prediction model.
        grid: The grid parameters.
        horizon: Number of grid steps H.
        dt: Control period in seconds.

    Returns:
        The prepared grids.

    Raises:
        ValueError: If the first grid step is not a single control period.
    """
    lengths = np.linspace(grid.min_length, grid.max_length, grid.n_lengths)
    steps = np.stack([geometric_steps(horizon, grid.n_fine, dt, t) for t in lengths])
    n_sub = np.ceil(steps.max(axis=0) / grid.substep - 1e-4).astype(int)
    if n_sub[0] != 1 or not np.allclose(steps[:, 0], dt):
        raise ValueError("The first grid step must be one control period, as one sub-step")
    sub_steps = np.stack([np.repeat(s / n_sub, n_sub) for s in steps])
    first = np.concatenate([[True] + [False] * (n - 1) for n in n_sub])
    return FeedbackGrids(
        lengths=steps.sum(axis=1),
        grids=build_grids(params, steps),
        sub_grids=build_grids(params, sub_steps),
        step=jnp.asarray(np.repeat(np.arange(horizon), n_sub)),
        first=jnp.asarray(first),
    )


def progress_on_sub_steps(
    theta0: Array,
    v_theta0: Array,
    dv_theta: Array,
    sub: SubSteps,
    path: ArcLengthPath,
    speed_limit: Array,
    gates: Array,
    gates_revealed: Array,
    limits: ProgressLimits,
) -> tuple[Array, Array, Array]:
    """Simulate the progress states at the sub-steps for one progress acceleration per grid step.

    As `mppi_mpcc.progress_rollout`, with the same speed limits, on the sub-steps.

    Args:
        theta0: Initial progress in meters.
        v_theta0: Initial progress speed in m/s.
        dv_theta: Progress acceleration of every grid step with shape (H,).
        sub: The sub-steps.
        path: The path to follow.
        speed_limit: Speed profile of the path in m/s on its grid, see `speed_profile`.
        gates: Position and normal vector of every gate with shape (n_gates, 6).
        gates_revealed: Whether each gate's true pose is known, with shape (n_gates,).
        limits: Limits of the progress states.

    Returns:
        - Progress with shape (S + 1,), including theta0.
        - Progress speed with shape (S + 1,), including v_theta0.
        - The progress accelerations that took effect in every grid step, after the speed
          limits, with shape (H,).
    """

    def step_fn(carry: tuple[Array, Array], inputs: tuple[Array, Array]) -> tuple[tuple, tuple]:
        k, dt = inputs
        v_max = progress_speed_cap(carry[0], path, speed_limit, gates, gates_revealed, limits)
        carry = progress_step(*carry, dv_theta[k], dt, path.length, v_max)
        return carry, carry

    _, (theta, v_theta) = jax.lax.scan(step_fn, (theta0, v_theta0), (sub.step, sub.dts))
    theta = jnp.concatenate((theta0[None], theta))
    v_theta = jnp.concatenate((v_theta0[None], v_theta))
    horizon = dv_theta.shape[0]
    starts = jnp.nonzero(sub.first, size=horizon)[0]
    ends = jnp.concatenate((starts[1:], jnp.array([sub.dts.shape[0]])))
    step_dts = jax.ops.segment_sum(sub.dts, sub.step, num_segments=horizon)
    return theta, v_theta, (v_theta[ends] - v_theta[starts]) / step_dts


def pursuit_action(
    x: Array,
    theta: Array,
    v_theta: Array,
    path: ArcLengthPath,
    tracking: TrackingParams,
    params: dict,
) -> Array:
    """Action of the tracking controller that pursues the path `lookahead` ahead of theta.

    `tracking_action` ignores the position error along the path, so the speed reference is the
    progress speed plus `k_lag` times the drone's lag behind theta, never negative.

    Args:
        x: State [pos, rpy, vel, drpy, thrust] with shape (13,).
        theta: Progress in meters.
        v_theta: Progress speed in m/s, the speed of the velocity reference along the path.
        path: The path to follow.
        tracking: Parameters of the tracking controller.
        params: Drone parameters of the prediction model.

    Returns:
        The action [roll, pitch, yaw, thrust] with shape (4,), not clipped.
    """
    p_theta, tangent_theta = path_lookup(path, theta)
    lag = jnp.dot(p_theta - x[:3], tangent_theta)
    speed = jnp.maximum(v_theta + tracking.k_lag * lag, 0.0)
    p_ref, tangent = path_lookup(path, theta + tracking.lookahead)
    return tracking_action(x, p_ref, speed * tangent, tangent, tracking, params, jnp.zeros(3))


def progress_feedback_rollout(
    x0: Array,
    sample: tuple[Array, Array, Array],
    *,
    theta0: Array,
    v_theta0: Array,
    sub: SubSteps,
    path: ArcLengthPath,
    speed_limit: Array,
    gates: Array,
    gates_revealed: Array,
    limits: ProgressLimits,
    lo: Array,
    hi: Array,
    params: dict,
    tracking: TrackingParams,
) -> ProgressFeedbackRollout:
    """Simulate one sample: its progress first, then the drone with the controller pursuing it.

    Args:
        x0: Initial state with shape (13,).
        sample: Offsets D with shape (H, 4), the feedback flag m (scalar, 1 or 0) and the progress
            accelerations with shape (H,).
        theta0: Initial progress in meters.
        v_theta0: Initial progress speed in m/s.
        sub: The sub-steps the rollout is simulated at.
        path: The path to follow.
        speed_limit: Speed profile of the path in m/s on its grid.
        gates: Position and normal vector of every gate with shape (n_gates, 6).
        gates_revealed: Whether each gate's true pose is known, with shape (n_gates,).
        limits: Limits of the progress states.
        lo: Lower input limits with shape (4,).
        hi: Upper input limits with shape (4,).
        params: Drone parameters of the prediction model.
        tracking: Parameters of the tracking controller.

    Returns:
        The rollout, see `ProgressFeedbackRollout`.
    """
    D, m, dv_theta = sample
    theta, v_theta, dv_effective = progress_on_sub_steps(
        theta0, v_theta0, dv_theta, sub, path, speed_limit, gates, gates_revealed, limits
    )

    def step_fn(x: Array, inputs: tuple) -> tuple[Array, tuple]:
        k, dt, disc, theta_k, v_theta_k = inputs
        pi = pursuit_action(x, theta_k, v_theta_k, path, tracking, params)
        u = jnp.clip(m * pi + D[k], lo, hi)
        x_next = dynamics_step(x, u, params, dt, disc)
        return x_next, (x_next, u, u - pi)

    inputs = (sub.step, sub.dts, sub.disc, theta[:-1], v_theta[:-1])
    _, (X, U, offsets) = jax.lax.scan(step_fn, x0, inputs)
    first = jnp.nonzero(sub.first, size=D.shape[0])[0]
    return ProgressFeedbackRollout(
        X=jnp.vstack((x0, X)),
        U=U,
        offsets=offsets[first],
        theta=theta,
        v_theta=v_theta,
        dv_theta=dv_effective,
    )


def time_weights(dts: Array, dt_control: float, discount_tau: float) -> tuple[Array, Array]:
    """Weights of the cost terms of the states and the sub-steps' inputs.

    A term is weighted by the length of its sub-step relative to the control period and
    discounted by exp(-t / discount_tau). The initial state counts as one control period.

    Args:
        dts: Sub-step lengths in seconds with shape (S,).
        dt_control: Control period in seconds.
        discount_tau: Time constant of the discount in seconds.

    Returns:
        The weights of the S + 1 states, at the end of every sub-step, and of the S inputs, at
        the start of every sub-step.
    """
    t = jnp.concatenate((jnp.zeros(1), jnp.cumsum(dts)))
    state_dts = jnp.concatenate((jnp.full(1, dt_control), dts))
    discount = jnp.exp(-t / discount_tau)
    return state_dts / dt_control * discount, dts / dt_control * discount[:-1]


def weighted_pp_cost(
    X: Array,
    U: Array,
    u_prev: Array,
    theta: Array,
    v_theta: Array,
    path: ArcLengthPath,
    cost_inputs: dict,
    state_weights: Array,
    input_weights: Array,
) -> Array:
    """The MPCC++ cost of `cost_pp.mpcc_pp_cost` with a weight on every state and input.

    Args:
        X: State trajectory with shape (S + 1, 13).
        U: Applied actions with shape (S, 4).
        u_prev: Previous control input with shape (4,).
        theta: Progress trajectory with shape (S + 1,).
        v_theta: Progress speed trajectory with shape (S + 1,), zero after a crash.
        path: The path to follow.
        cost_inputs: See `cost_pp.CorridorObjective.cost_inputs`.
        state_weights: Weights of the state terms with shape (S + 1,), see `time_weights`.
        input_weights: Weights of the input terms with shape (S,).

    Returns:
        The scalar cost.
    """
    weights = cost_inputs["weights"]
    path_pos, tangent = path_lookup(path, theta)
    contour, lag = contouring_errors(X[:, :3], path_pos, tangent)
    n, b = tunnel_frame(tangent)
    e_n = jnp.sum(contour * n, axis=-1)
    e_b = jnp.sum(contour * b, axis=-1)
    half_width = profile_lookup(cost_inputs["half_width"], path.length, theta)
    r_v_theta = progress_speed_weight(
        path_pos,
        cost_inputs["gates_pos"],
        cost_inputs["gates_revealed"],
        cost_inputs["slow_radius"],
        weights,
    )

    state_cost = (
        weights["q_contour_h"] * e_n**2
        + weights["q_contour_v"] * e_b**2
        + weights["q_lag"] * lag**2
        + weights["q_rates_rp"] * jnp.sum(X[:, 9:11] ** 2, axis=-1)
        + weights["q_rates_yaw"] * X[:, 11] ** 2
        + r_v_theta * v_theta**2
        - weights["mu"] * v_theta
        + weights["w_tunnel"] * tunnel_barrier(e_n, e_b, half_width, weights["alpha"])
    )
    command_change = jnp.diff(jnp.vstack((u_prev, U)), axis=0)
    input_cost = jnp.sum(weights["r_du"] * command_change**2, axis=-1)
    return jnp.sum(state_weights * state_cost) + jnp.sum(input_weights * input_cost)


def timed_gate_pass_reward(
    pos: Array, next_gates: Array, active: Array, weight: float, t: Array
) -> Array:
    """`mppi_mpcc.gate_pass_reward` with the fraction of the horizon's time left after a pass.

    Args:
        pos: Positions with shape (S + 1, 3).
        next_gates: Center and unit pass direction of the next gates with shape (n, 6).
        active: Whether each of the next gates exists, with shape (n,).
        weight: Reward for passing a gate right at the start of the horizon.
        t: Time in seconds of every position with shape (S + 1,).

    Returns:
        The scalar reward, zero if no gate is passed.
    """
    _, pass_index = gate_crossing_events(pos, next_gates, active)
    return weight * jnp.sum((t[-1] - t[pass_index]) / t[-1])


def rollout_cost(
    r: ProgressFeedbackRollout,
    *,
    dts: Array,
    u_prev: Array,
    path: ArcLengthPath,
    cost_inputs: dict,
    gates: Array,
    next_gates: Array,
    next_gates_active: Array,
    obstacles_pos: Array,
    obstacles_inflation: Array,
    pos_limits: Array,
    drone_radius: Array,
    gate_margin: Array,
    obstacle_radius: Array,
    collision_weights: dict,
    dt_control: float,
    discount_tau: float,
) -> Array:
    """Cost of one rollout: crash check, MPCC++ cost, collision cost and gate pass reward.

    As `rollout_cost` in `mppi_mpcc.mppi_mpcc_update` with `gate_crossings`, on the sub-steps
    with the weights of `time_weights`.

    Args:
        r: The rollout.
        dts: Sub-step lengths in seconds with shape (S,).
        u_prev: Previous control input with shape (4,).
        path: The path to follow.
        cost_inputs: See `cost_pp.CorridorObjective.cost_inputs`.
        gates: Position and normal vector of every gate with shape (n_gates, 6).
        next_gates: The next gates of the sequence, see `mppi_mpcc.missed_gate_mask`.
        next_gates_active: Whether each of next_gates exists.
        obstacles_pos: Obstacle positions with shape (n_obstacles, 3).
        obstacles_inflation: Extra obstacle radius in meters with shape (n_obstacles,).
        pos_limits: Lower and upper position limits with shape (2, 3).
        drone_radius: Collision radius of the drone in meters.
        gate_margin: Extra radius in meters of the drone in the gate contact check.
        obstacle_radius: Collision radius of the obstacle poles in meters.
        collision_weights: Obstacle, crash and gate pass weights, see `CollisionWeights`.
        dt_control: Control period in seconds.
        discount_tau: Time constant of the discount in seconds.

    Returns:
        The scalar cost.
    """
    state_weights, input_weights = time_weights(dts, dt_control, discount_tau)
    radius = drone_radius + obstacle_radius
    pos = r.X[:, :3]
    clearance = obstacle_clearance(pos, obstacles_pos, obstacles_inflation, radius)
    crashed = crash_mask(
        pos, clearance - OBSTACLE_CRASH_MARGIN, gates, pos_limits, drone_radius + gate_margin
    )
    crashed = crashed | missed_gate_mask(pos, next_gates, next_gates_active)
    # A crashed rollout stays where it crashed and earns no progress from then on
    X = freeze_after_crash(r.X, crashed)
    pos = X[:, :3]
    clearance = jnp.maximum(
        obstacle_clearance(pos, obstacles_pos, obstacles_inflation, radius), 0.0
    )
    obstacle_cost = jnp.exp(-0.5 * clearance**2 / collision_weights["obstacle_sigma"] ** 2)
    collision = jnp.sum(
        state_weights
        * (collision_weights["w_obs"] * obstacle_cost + collision_weights["w_crash"] * crashed)
    )
    path_cost = weighted_pp_cost(
        X,
        r.U,
        u_prev,
        r.theta,
        r.v_theta * ~crashed,
        path,
        cost_inputs,
        state_weights,
        input_weights,
    )
    t = jnp.concatenate((jnp.zeros(1), jnp.cumsum(dts)))
    reward = timed_gate_pass_reward(
        pos, next_gates, next_gates_active, collision_weights["w_gate_pass"], t
    )
    return path_cost + collision - reward


class FeedbackUpdate(NamedTuple):
    """Result of `feedback_mpcc_update`."""

    D: Array  # (H, 4) updated offsets
    dv_theta: Array  # (H,) updated progress accelerations
    action: Array  # (4,) action to apply now
    theta: Array  # (S + 1,) progress of the updated plan
    v_theta: Array  # (S + 1,) progress speed of the updated plan
    plan_path: Array  # (S + 1, 3) path positions at the plan's progress
    ess: Array  # effective sample size
    lam: Array  # softmin temperature
    vis_pos: Array  # (N_VIS_BEST + N_VIS_RANDOM, S + 1, 3) positions of the drawn rollouts
    vis_weights: Array  # (N_VIS_BEST + N_VIS_RANDOM,) their weights
    mean_path: Array  # (S + 1, 3) positions of the updated plan's rollout


def feedback_mpcc_update(
    key: Array,
    x0: Array,
    theta0: Array,
    v_theta0: Array,
    D_nom: Array,
    dv_theta_nom: Array,
    u_prev: Array,
    grid_index: Array,
    grid_index_prev: Array,
    path: ArcLengthPath,
    speed_limit: Array,
    gates: Array,
    gates_revealed: Array,
    next_gates: Array,
    next_gates_active: Array,
    obstacles_pos: Array,
    obstacles_inflation: Array,
    pos_limits: Array,
    cost_inputs: dict,
    *,
    grids: FeedbackGrids,
    limits: ProgressLimits,
    params: dict,
    tracking: TrackingParams,
    lo: Array,
    hi: Array,
    U_hover: Array,
    n_samples: int,
    sigma: Array,
    sigma_dt_exponent: float,
    sigma_dv_theta: float,
    delta_decay: float,
    target_ess: float,
    discount_tau: float,
    dt: float,
    drone_radius: Array,
    gate_margin: Array,
    obstacle_radius: Array,
    collision_weights: dict,
) -> FeedbackUpdate:
    """One MPPI iteration with feedback rollouts that pursue the sampled progress.

    Args:
        key: JAX PRNG key.
        x0: Current state with shape (13,).
        theta0: Current progress in meters.
        v_theta0: Current progress speed in m/s.
        D_nom: Offsets of the last step on its grid, with shape (H, 4).
        dv_theta_nom: Progress accelerations of the last step on its grid, with shape (H,).
        u_prev: Last applied action with shape (4,).
        grid_index: Index of the time grid to plan on.
        grid_index_prev: Index of the time grid of D_nom and dv_theta_nom.
        path: The path to follow.
        speed_limit: Speed profile of the path in m/s on its grid.
        gates: Position and normal vector of every gate with shape (n_gates, 6).
        gates_revealed: Whether each gate's true pose is known, with shape (n_gates,).
        next_gates: The next gates of the sequence, see `mppi_mpcc.missed_gate_mask`.
        next_gates_active: Whether each of next_gates exists.
        obstacles_pos: Obstacle positions with shape (n_obstacles, 3).
        obstacles_inflation: Extra obstacle radius in meters with shape (n_obstacles,).
        pos_limits: Lower and upper position limits with shape (2, 3).
        cost_inputs: See `cost_pp.CorridorObjective.cost_inputs`.
        grids: The prepared time grids.
        limits: Limits of the progress states.
        params: Drone parameters of the prediction model.
        tracking: Parameters of the tracking controller.
        lo: Lower input limits with shape (4,).
        hi: Upper input limits with shape (4,).
        U_hover: Hover action sequence with shape (H, 4), the open-loop fallback sample.
        n_samples: Number of samples.
        sigma: Offset noise per channel with shape (4,) on steps of one control period.
        sigma_dt_exponent: See `FeedbackMPCCPPParams.sigma_dt_exponent`.
        sigma_dv_theta: Progress acceleration noise in m/s^2 on steps of one control period,
            scaled like sigma on longer steps.
        delta_decay: Factor on the warm-started offsets.
        target_ess: Desired effective sample size as a fraction of n_samples.
        discount_tau: Time constant of the cost's discount in seconds.
        dt: Control period in seconds.
        drone_radius: Collision radius of the drone in meters.
        gate_margin: Extra radius in meters of the drone in the gate contact check.
        obstacle_radius: Collision radius of the obstacle poles in meters.
        collision_weights: Obstacle, crash and gate pass weights, see `CollisionWeights`.

    Returns:
        The update, see `FeedbackUpdate`.
    """
    grid = select_grid(grids.grids, grid_index)
    sub_grid = select_grid(grids.sub_grids, grid_index)
    dts_prev = select_grid(grids.grids, grid_index_prev).dts
    sub = SubSteps(step=grids.step, first=grids.first, dts=sub_grid.dts, disc=sub_grid.disc)
    # Past the old horizon's end, the offsets are 0 (the tracking controller alone) and so is the
    # progress acceleration (constant progress speed)
    D_nom = delta_decay * resample_actions(D_nom, dts_prev, grid.dts, dt, hold_last=False)
    dv_column = resample_actions(dv_theta_nom[:, None], dts_prev, grid.dts, dt, hold_last=False)
    dv_theta_nom = dv_column[:, 0]
    # Longer steps get less noise, on the offsets and the progress accelerations alike: a
    # progress acceleration acts over the whole step, so on long steps the same noise would swing
    # the progress speed far beyond what the drone can follow
    step_scale = (dt / grid.dts) ** sigma_dt_exponent
    sigma_steps = sigma * step_scale[:, None]
    sigma_dv_steps = sigma_dv_theta * step_scale

    def sample_fn(key: Array, U_nom: Array) -> tuple[Array, Array, Array]:
        key_u, key_dv = jax.random.split(key)
        D, m = feedback_samples(
            key_u,
            U_nom,
            sigma=sigma_steps,
            n_samples=n_samples,
            U_hover=U_hover,
            n_near=0,
            near_fraction=0.0,
        )
        noise = jax.random.normal(key_dv, (n_samples, dv_theta_nom.shape[0]))
        dv = jnp.clip(dv_theta_nom + sigma_dv_steps * noise, -limits.dv_max, limits.dv_max)
        return D, m, dv.at[0].set(dv_theta_nom)

    progress = {
        "path": path,
        "speed_limit": speed_limit,
        "gates": gates,
        "gates_revealed": gates_revealed,
        "limits": limits,
    }

    def rollout_fn(x: Array, sample: tuple[Array, Array, Array]) -> ProgressFeedbackRollout:
        return progress_feedback_rollout(
            x,
            sample,
            theta0=theta0,
            v_theta0=v_theta0,
            sub=sub,
            lo=lo,
            hi=hi,
            params=params,
            tracking=tracking,
            **progress,
        )

    def cost_fn(r: ProgressFeedbackRollout, _sample: tuple) -> Array:
        return rollout_cost(
            r,
            dts=sub.dts,
            u_prev=u_prev,
            path=path,
            cost_inputs=cost_inputs,
            gates=gates,
            next_gates=next_gates,
            next_gates_active=next_gates_active,
            obstacles_pos=obstacles_pos,
            obstacles_inflation=obstacles_inflation,
            pos_limits=pos_limits,
            drone_radius=drone_radius,
            gate_margin=gate_margin,
            obstacle_radius=obstacle_radius,
            collision_weights=collision_weights,
            dt_control=dt,
            discount_tau=discount_tau,
        )

    D_new, info = mppi_update(
        key=key,
        x0=x0,
        U_nom=D_nom,
        sample_fn=sample_fn,
        cost_fn=cost_fn,
        rollout_fn=rollout_fn,
        target_ess=target_ess,
        averaged_fn=lambda r, _sample: r.offsets,
    )
    dv_theta_new = jnp.sum(info.weights[:, None] * info.rollouts.dv_theta, axis=0)
    mean = rollout_fn(x0, (D_new, jnp.ones(()), dv_theta_new))
    # The first sub-step is the first grid step, so its action is the action to apply now
    action = mean.U[0]

    best = jax.lax.top_k(-info.costs, N_VIS_BEST)[1]
    strided = jnp.arange(N_VIS_RANDOM) * (n_samples // N_VIS_RANDOM)
    vis_idx = jnp.concatenate((best, strided))
    return FeedbackUpdate(
        D=D_new,
        dv_theta=dv_theta_new,
        action=action,
        theta=mean.theta,
        v_theta=mean.v_theta,
        plan_path=path_lookup(path, mean.theta)[0],
        ess=info.ess,
        lam=info.lam,
        vis_pos=info.rollouts.X[vis_idx, :, :3],
        vis_weights=info.weights[vis_idx],
        mean_path=mean.X[:, :3],
    )


class FeedbackMPPIMPCC(MPPIMPCC):
    """`MPPIMPCC` with feedback rollouts that pursue the sampled progress, on non-uniform grids.

    Every step plans on the shortest prepared horizon that reaches the gate `grid.n_gates` ahead,
    as `attitude_mppi.py` does.
    """

    def __init__(
        self,
        obs: dict[str, NDArray[np.floating]],
        config: dict,
        planner: GatePathPlanner,
        objective: MPCCObjective,
        params: FeedbackMPCCPPParams,
        **kwargs: Any,
    ):
        """Initialize the optimizer and compile the update.

        Args:
            obs: The initial observation of the environment's state.
            config: The race configuration.
            planner: Planner of the path to follow, with the progress of its gates.
            objective: The MPCC++ objective, `cost_pp.CorridorObjective`.
            params: The controller's parameters.
            **kwargs: Further arguments of `MPPIMPCC`, except horizon, collision, sampling and
                visualization, which come from params.
        """
        dt = 1 / config.env.freq
        model = load_params(Dynamics.so_rpy_rotor_drag, config.sim.drone)
        self._grids = prepare_grids(model, params.grid, params.horizon, dt)
        self._grid_params = params.grid
        self._grid_index = self._grid_index_prev = len(self._grids.lengths) - 1
        self._D_nom = jnp.zeros((params.horizon, 4))
        lo, hi = action_limits(model)
        hover = jnp.array([0.0, 0.0, 0.0, hover_thrust(model)])
        # The collision weights are compile-time constants, as in `MPPIMPCC`
        self._feedback_update = jax.jit(
            partial(
                feedback_mpcc_update,
                grids=self._grids,
                limits=objective.limits,
                params=model,
                tracking=params.tracking,
                lo=lo,
                hi=hi,
                U_hover=jnp.tile(hover, (params.horizon, 1)),
                n_samples=params.sampling.n_samples,
                sigma=params.sampling.sigma,
                sigma_dt_exponent=params.sigma_dt_exponent,
                sigma_dv_theta=params.sampling.sigma_dv_theta,
                delta_decay=params.delta_decay,
                target_ess=params.sampling.target_ess,
                discount_tau=params.discount_tau,
                dt=dt,
                collision_weights=dataclasses.asdict(params.collision),
            )
        )
        super().__init__(
            obs,
            config,
            planner,
            objective,
            horizon=params.horizon,
            collision=params.collision,
            sampling=params.sampling,
            visualization=params.visualization,
            **kwargs,
        )

    def _run_update(
        self, key: Array, obs: dict[str, NDArray[np.floating]], theta0: float
    ) -> FeedbackUpdate:
        """Run one MPPI iteration from the current observation."""
        gates_normal = R.from_quat(obs["gates_quat"]).apply([1, 0, 0])
        gates, gates_active = next_gates(obs, gates_normal)
        return self._feedback_update(
            key,
            self._state(obs),
            jnp.float32(theta0),
            jnp.float32(self._v_theta_pred),
            self._D_nom,
            self._dv_theta_nom,
            self._u_prev,
            self._grid_index,
            self._grid_index_prev,
            self._path,
            self._objective.speed_limit,
            jnp.asarray(np.hstack((obs["gates_pos"], gates_normal))),
            jnp.asarray(obs["gates_visited"]),
            gates,
            gates_active,
            jnp.asarray(obs["obstacles_pos"]),
            jnp.asarray(
                np.where(obs["obstacles_visited"], 0.0, self._obstacle_uncertainty),
                dtype=jnp.float32,
            ),
            self._rollout_pos_limits(),
            self._objective.cost_inputs(obs),
            drone_radius=self._drone_radius,
            gate_margin=self._gate_margin,
            obstacle_radius=self._obstacle_radius,
        )

    def _update_and_act(
        self, key: Array, obs: dict[str, NDArray[np.floating]], theta0: float
    ) -> NDArray[np.floating]:
        """Choose the horizon, run the MPPI update, keep its plan and return the action."""
        self._select_horizon(obs, theta0)
        update = self._run_update(key, obs, theta0)
        if self._render:
            self._planned_path.update(
                self._reference, theta0, np.asarray(update.plan_path), np.asarray(update.theta)
            )
            preview = RolloutPreview(update.vis_pos, update.vis_weights, update.mean_path)
            self._visualizer.update(obs, preview)
        self._u_prev = update.action
        # The first sub-step is one control period, so index 1 is the next step's prediction
        self._theta_pred = float(update.theta[1])
        self._v_theta_pred = float(update.v_theta[1])
        # Kept on this step's grid: the next update shifts them onto its own grid
        self._D_nom = update.D
        self._dv_theta_nom = update.dv_theta
        self._grid_index_prev = self._grid_index
        return np.asarray(update.action, dtype=np.float32)

    def _select_horizon(self, obs: dict[str, NDArray[np.floating]], theta0: float):
        """Choose the shortest prepared horizon that reaches the gate `grid.n_gates` ahead."""
        gate_progress = self._planner.gate_progress
        index = min(
            int(obs["n_gates_passed"]) + self._grid_params.n_gates - 1, len(gate_progress) - 1
        )
        distance = max(float(gate_progress[index]) - theta0, 0.0)
        needed = distance / self._grid_params.gate_speed + self._grid_params.margin
        lengths = self._grids.lengths
        self._grid_index = min(int(np.searchsorted(lengths, needed)), len(lengths) - 1)
