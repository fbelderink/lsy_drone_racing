"""Sampling-based MPC (MPPI) with the contouring cost (MPCC) of `mpcc/cost.py`.

The path to follow comes from any planner implementing `planner/interface.py` as a
`ProgressReference`, so this module does not depend on how the path is generated. The cost and the
limits of the progress states come from an objective (`MPCCObjective`): `ContouringObjective` here
for the cost of `mpcc/cost.py`, and `mpcc/cost_pp.CorridorObjective` for MPCC++.

Instead of tracking a time-indexed reference, the controller samples a virtual progress
acceleration dv_theta next to the commands, so it chooses itself how fast to move along the planned
path. The progress theta of the first state is measured by projecting the drone onto the path every
step, so replans that change the path's arc length need no extra handling.

The rollouts use the `so_rpy_rotor_drag` model of `mppi/dynamics.py`, and its state and input
conventions:

    x = [pos(3), rpy(3), vel(3), drpy(3), thrust(1)]  (thrust is the lagged collective thrust in N)
    u = [roll, pitch, yaw, thrust]  (thrust is the commanded total collective thrust in N)
"""

from __future__ import annotations

import dataclasses
from functools import partial
from typing import TYPE_CHECKING, Protocol

import jax
import jax.numpy as jnp
import numpy as np
from crazyflow.dynamics import Dynamics, load_params
from crazyflow.dynamics.utils.rotation import ang_vel2rpy_rates
from scipy.spatial.transform import Rotation as R

from lsy_drone_racing.control.mpcc.config import weights_dict
from lsy_drone_racing.control.mpcc.cost import ProgressLimits, mpcc_cost, progress_step
from lsy_drone_racing.control.mpcc.path import (
    carry_progress,
    closest_progress,
    path_from_reference,
    path_lookup,
    profile_lookup,
    speed_profile,
)
from lsy_drone_racing.control.mppi.dynamics import action_limits, discretize, hover_thrust, rollout
from lsy_drone_racing.control.mppi.update import adaptive_lambda
from lsy_drone_racing.control.mppi.visualization import (
    N_VIS_BEST,
    N_VIS_RANDOM,
    RolloutPreview,
    Visualizer,
)
from lsy_drone_racing.control.utils.collision import (
    GATE_INNER_HALF_WIDTH,
    gate_contact,
    obstacle_clearance,
)
from lsy_drone_racing.control.utils.utils import (
    drone_collision_radius,
    gate_geometry,
    obstacle_position_uncertainty,
    obstacle_radius,
)

if TYPE_CHECKING:
    from crazyflow import Sim
    from jax import Array
    from numpy.typing import NDArray

    from lsy_drone_racing.control.mpcc.config import (
        CollisionWeights,
        ContouringParams,
        SamplingParams,
        VisualizationParams,
    )
    from lsy_drone_racing.control.mpcc.path import ArcLengthPath
    from lsy_drone_racing.control.mppi.dynamics import Discretization
    from lsy_drone_racing.control.planner.interface import PathPlanner
    from lsy_drone_racing.control.planner.reference import ProgressReference

# Horizontal distance in meters from a gate whose true pose is not revealed yet within which the
# progress speed is capped at `ProgressLimits.v_slow`. The pose is revealed at 0.7 m, and arriving
# slowly leaves time to correct towards it.
SLOW_RADIUS = 1.0
CURVATURE_DS = 0.05  # Arc length in meters over which the curvature is measured
PROGRESS_WINDOW = (0.2, 0.2)  # (behind, ahead) in meters around the predicted progress to search
# Clearance in meters to an obstacle below which a rollout counts as crashed. Without it the
# optimizer plans to graze poles, and the model's prediction error then turns that into contact.
OBSTACLE_CRASH_MARGIN = 0.02
# Distance in meters inside the safety limits (`env.track.safety_limits`) beyond which a rollout
# counts as crashed. The real environment ends the episode at the limits, and the model's
# prediction error otherwise carries the drone past them in tight turns next to the limits. The
# floor keeps no margin, since the drone starts on it.
POS_LIMIT_MARGIN = 0.05
# Height in meters above its start at which the drone counts as airborne. Until then the floor
# carries the drone, which the model does not know: with the thrust still building up, every rollout
# sinks below the floor, counts as crashed and earns no progress, so the drone waits on the ground.
# The rollouts' crash check therefore ignores the floor until takeoff.
TAKEOFF_CLIMB = 0.05
# Number of upcoming gates of the sequence whose missed crossings count as crashes, see
# `missed_gate_mask`. The horizon can reach the gate after the next one, e.g. between stacked gates.
N_CHECKED_GATES = 2
# Half-width in meters of the square around a gate's center within which a crossing of its plane
# outside the opening counts as missing the gate. The plane is infinite, and a path may cross it
# legitimately far from the gate.
MISSED_GATE_RADIUS = 1.0


def crash_mask(
    pos: Array, clearance: Array, gates: Array, pos_limits: Array, drone_radius: float
) -> Array:
    """Flag every step from the first crash on.

    A crash is contact with an obstacle or a gate, or leaving the position limits, which also
    covers hitting the floor. The initial state is never flagged, so all rollouts are not equally
    crashed when the drone starts on the ground or the contact model is conservative.

    Args:
        pos: Positions with shape (H + 1, 3).
        clearance: Clearance to the nearest obstacle with shape (H + 1,), see `obstacle_clearance`.
        gates: Position and normal vector of every gate with shape (n_gates, 6).
        pos_limits: Lower and upper position limits with shape (2, 3).
        drone_radius: Collision radius of the drone in meters.

    Returns:
        Crash flags with shape (H + 1,), True from the first crash to the end.
    """
    outside = jnp.any((pos < pos_limits[0]) | (pos > pos_limits[1]), axis=-1)
    # Once the drone is outside the limits, every rollout would count as crashed from its first
    # step, all would cost the same, and nothing would steer the drone back. So the limits only
    # count for rollouts that start inside them.
    outside = outside & ~outside[0]
    contact = (clearance <= 0) | gate_contact(pos, gates, drone_radius) | outside
    contact = contact.at[0].set(False)
    return jnp.cumsum(contact) > 0


def freeze_after_crash(X: Array, crashed: Array) -> Array:
    """Hold the state of the first crashed step for the rest of the rollout.

    Args:
        X: State trajectory with shape (H + 1, 13).
        crashed: Crash flags with shape (H + 1,), see `crash_mask`.

    Returns:
        The state trajectory with shape (H + 1, 13).
    """
    first_crash = jnp.argmax(crashed)
    return jnp.where(crashed[:, None], X[first_crash], X)


def plane_crossings(pos: Array, gate: Array) -> tuple[Array, Array]:
    """Find the steps in which a trajectory crosses a gate's plane in its pass direction.

    The signed distance to the plane changes from negative to non-negative between two steps, and
    the crossing point is interpolated linearly between them. Its offset from the gate's center is
    split along the gate's horizontal axis and the world's z-axis, so the gate's small roll and
    pitch are ignored, as in `gate_contact`.

    Args:
        pos: Positions with shape (H + 1, 3).
        gate: Center and unit pass direction of the gate with shape (6,).

    Returns:
        - Whether the trajectory crosses the plane between steps i and i + 1, with shape (H,).
        - Largest absolute in-plane offset in meters of each crossing point from the gate's center,
          with shape (H,). Meaningless where there is no crossing.
    """
    center, direction = gate[:3], gate[3:]
    signed_distance = (pos - center) @ direction
    crosses = (signed_distance[:-1] < 0) & (signed_distance[1:] >= 0)
    # Fraction of the step at which the plane is crossed; the guard only matters without a crossing
    step_change = signed_distance[:-1] - signed_distance[1:]
    fraction = signed_distance[:-1] / jnp.where(crosses, step_change, 1.0)
    offset = pos[:-1] + fraction[:, None] * (pos[1:] - pos[:-1]) - center
    horizontal_axis = jnp.cross(direction, jnp.array([0.0, 0.0, 1.0]))
    horizontal_axis = horizontal_axis / jnp.linalg.norm(horizontal_axis)
    in_plane = jnp.maximum(jnp.abs(offset @ horizontal_axis), jnp.abs(offset[:, 2]))
    return crosses, in_plane


def gate_crossing_events(pos: Array, next_gates: Array, active: Array) -> tuple[Array, Array]:
    """Find where a trajectory misses or passes the next gates.

    Missing a gate means crossing its plane in its pass direction outside its opening, within
    MISSED_GATE_RADIUS of its center; passing it means crossing the plane in its pass direction
    through the opening. Crossings against the pass direction do not count, so a trajectory may
    fly around a gate to its approach side. A gate after the next one is only checked after the
    trajectory has passed the gate before it: until then, the drone may still have to cross its
    plane elsewhere.

    Args:
        pos: Positions with shape (H + 1, 3).
        next_gates: Center and unit pass direction of the next gates in their order, with shape
            (n, 6).
        active: Whether each of the next gates exists, with shape (n,). The sequence may end.

    Returns:
        - Whether a gate is missed between steps i and i + 1, with shape (H,).
        - Index i of the step after which each gate is passed, H if it is not, with shape (n,).
    """
    horizon = pos.shape[0] - 1
    step = jnp.arange(horizon)
    missed = jnp.zeros(horizon, dtype=bool)
    pass_index = []
    # Crossings from this index on count for the current gate
    first_checked = jnp.int32(0)
    for gate, gate_active in zip(next_gates, active):
        crosses, in_plane = plane_crossings(pos, gate)
        checked = crosses & (step >= first_checked) & gate_active
        through_opening = checked & (in_plane < GATE_INNER_HALF_WIDTH)
        missed |= checked & ~through_opening & (in_plane < MISSED_GATE_RADIUS)
        passed_at = jnp.where(jnp.any(through_opening), jnp.argmax(through_opening), horizon)
        pass_index.append(passed_at)
        # The next gate counts after this gate is passed, never if it is not passed
        first_checked = passed_at + 1
    return missed, jnp.stack(pass_index)


def missed_gate_mask(pos: Array, next_gates: Array, active: Array) -> Array:
    """Flag every step from the first time a trajectory misses one of the next gates.

    See `gate_crossing_events` for what counts as missing a gate.

    Args:
        pos: Positions with shape (H + 1, 3).
        next_gates: Center and unit pass direction of the next gates in their order, with shape
            (n, 6).
        active: Whether each of the next gates exists, with shape (n,).

    Returns:
        Flags with shape (H + 1,), True from the step after the missed crossing to the end.
    """
    missed, _ = gate_crossing_events(pos, next_gates, active)
    return jnp.cumsum(jnp.concatenate((jnp.array([False]), missed))) > 0


def gate_pass_reward(pos: Array, next_gates: Array, active: Array, weight: float) -> Array:
    """Reward for passing the next gates through their openings, see `gate_crossing_events`.

    Each pass earns the weight times the fraction of the horizon left after it, so passing sooner
    earns more. A flat reward would rate a pass at the end of the horizon as high as one at its
    start.

    Args:
        pos: Positions with shape (H + 1, 3).
        next_gates: Center and unit pass direction of the next gates in their order, with shape
            (n, 6).
        active: Whether each of the next gates exists, with shape (n,).
        weight: Reward for passing a gate right at the start of the horizon.

    Returns:
        The scalar reward, zero if no gate is passed.
    """
    horizon = pos.shape[0] - 1
    _, pass_index = gate_crossing_events(pos, next_gates, active)
    return weight * jnp.sum((horizon - pass_index) / horizon)


def collision_cost(clearance: Array, crashed: Array, weights: dict) -> Array:
    """Exponential cost on the obstacle clearance plus a sparse cost on crashed steps.

    Args:
        clearance: Clearance to the nearest obstacle with shape (H + 1,).
        crashed: Crash flags with shape (H + 1,).
        weights: Cost weights by name, see `mpcc/config.CollisionWeights`.

    Returns:
        The scalar cost.
    """
    # Clipped so the cost does not fall again inside an obstacle
    d = jnp.maximum(clearance, 0.0)
    obstacle_cost = jnp.sum(jnp.exp(-0.5 * d**2 / weights["obstacle_sigma"] ** 2))
    return weights["w_obs"] * obstacle_cost + weights["w_crash"] * jnp.sum(crashed)


def progress_speed_cap(
    theta: Array,
    path: ArcLengthPath,
    speed_limit: Array,
    gates: Array,
    gates_revealed: Array,
    limits: ProgressLimits,
) -> Array:
    """Largest progress speed in m/s at a progress, see `progress_rollout`.

    Args:
        theta: Progress in meters.
        path: The path to follow.
        speed_limit: Speed profile of the path in m/s on its grid, see `speed_profile`.
        gates: Position and normal vector of every gate with shape (n_gates, 6).
        gates_revealed: Whether each gate's true pose is known, with shape (n_gates,).
        limits: Limits of the progress states.

    Returns:
        The speed limit, a scalar.
    """
    path_xy = path_lookup(path, theta)[0][:2]
    gate_xy_distance = jnp.linalg.norm(gates[:, :2] - path_xy, axis=-1)
    near_unrevealed = jnp.any((gate_xy_distance < SLOW_RADIUS) & ~gates_revealed)
    v_theta_max = jnp.where(near_unrevealed, limits.v_slow, limits.v_max)
    return jnp.minimum(v_theta_max, profile_lookup(speed_limit, path.length, theta))


def progress_rollout(
    theta0: Array,
    v_theta0: Array,
    dv_theta: Array,
    path: ArcLengthPath,
    speed_limit: Array,
    gates: Array,
    gates_revealed: Array,
    dt: float,
    limits: ProgressLimits,
) -> tuple[Array, Array, Array]:
    """Simulate the progress states for a sequence of progress accelerations.

    The progress speed is capped at limits.v_slow where the path is near an unrevealed gate, and at
    limits.v_max elsewhere, and everywhere by the path's speed profile.

    Args:
        theta0: Initial progress in meters.
        v_theta0: Initial progress speed in m/s.
        dv_theta: Progress accelerations with shape (H,).
        path: The path to follow.
        speed_limit: Speed profile of the path in m/s on its grid, see `speed_profile`.
        gates: Position and normal vector of every gate with shape (n_gates, 6).
        gates_revealed: Whether each gate's true pose is known, with shape (n_gates,).
        dt: Integration step in seconds.
        limits: Limits of the progress states.

    Returns:
        - Progress with shape (H + 1,), including theta0.
        - Progress speed with shape (H + 1,), including v_theta0.
        - The effective progress accelerations with shape (H,), after the speed limits.
    """

    def step_fn(carry: tuple[Array, Array], dv: Array) -> tuple[tuple, tuple]:
        v_theta_max = progress_speed_cap(carry[0], path, speed_limit, gates, gates_revealed, limits)
        theta_next, v_theta_next = progress_step(*carry, dv, dt, path.length, v_theta_max)
        return (theta_next, v_theta_next), (theta_next, v_theta_next)

    _, (theta, v_theta) = jax.lax.scan(step_fn, (theta0, v_theta0), dv_theta)
    theta = jnp.concatenate((theta0[None], theta))
    v_theta = jnp.concatenate((v_theta0[None], v_theta))
    return theta, v_theta, jnp.diff(v_theta) / dt


def mpcc_rollout_cost(
    X: Array,
    U: Array,
    theta: Array,
    v_theta: Array,
    dv_theta: Array,
    *,
    u_prev: Array,
    path: ArcLengthPath,
    cost_fn: CostFunction,
    cost_inputs: dict,
    gates: Array,
    obstacles_pos: Array,
    obstacles_inflation: Array,
    pos_limits: Array,
    drone_radius: Array,
    gate_margin: Array,
    obstacle_radius: Array,
    collision_weights: dict,
    next_gates: Array,
    next_gates_active: Array,
    gate_crossings: bool,
) -> Array:
    """Cost of one rollout of the drone and the progress: path following plus collisions.

    A rollout that crashes stays where it crashed and earns no progress from then on.

    Args:
        X: States with shape (H + 1, 13).
        U: Commands with shape (H, 4).
        theta: Progress in meters with shape (H + 1,).
        v_theta: Progress speed in m/s with shape (H + 1,).
        dv_theta: Effective progress accelerations with shape (H,).
        u_prev: Previous command with shape (4,).
        path: The path to follow.
        cost_fn: Path-following cost of one rollout, see `CostFunction`.
        cost_inputs: Weights and arrays passed on to cost_fn.
        gates: Position and normal vector of every gate with shape (n_gates, 6).
        obstacles_pos: Obstacle positions with shape (n_obstacles, 3).
        obstacles_inflation: Extra obstacle radius in meters with shape (n_obstacles,).
        pos_limits: Lower and upper position limits with shape (2, 3).
        drone_radius: Collision radius of the drone in meters.
        gate_margin: Extra radius in meters of the drone in the gate contact check.
        obstacle_radius: Collision radius of the obstacle poles in meters.
        collision_weights: Obstacle and crash cost weights by name.
        next_gates: The next gates of the sequence, see `missed_gate_mask`.
        next_gates_active: Whether each of next_gates exists.
        gate_crossings: Whether missing one of next_gates counts as a crash and passing one earns
            collision_weights["w_gate_pass"].

    Returns:
        The scalar cost.
    """
    radius = drone_radius + obstacle_radius
    clearance = obstacle_clearance(X[:, :3], obstacles_pos, obstacles_inflation, radius)
    crashed = crash_mask(
        X[:, :3], clearance - OBSTACLE_CRASH_MARGIN, gates, pos_limits, drone_radius + gate_margin
    )
    if gate_crossings:
        crashed = crashed | missed_gate_mask(X[:, :3], next_gates, next_gates_active)
    # A crashed rollout stays where it crashed and earns no progress from then on
    X = freeze_after_crash(X, crashed)
    clearance = obstacle_clearance(X[:, :3], obstacles_pos, obstacles_inflation, radius)
    contouring = cost_fn(X, U, u_prev, theta, v_theta * ~crashed, dv_theta, path, cost_inputs)
    cost = contouring + collision_cost(clearance, crashed, collision_weights)
    if gate_crossings:
        # From the frozen trajectory, so a pass after a crash earns nothing
        cost -= gate_pass_reward(
            X[:, :3], next_gates, next_gates_active, collision_weights["w_gate_pass"]
        )
    return cost


def mppi_mpcc_update(
    key: Array,
    x0: Array,
    theta0: Array,
    v_theta0: Array,
    U_nom: Array,
    dv_theta_nom: Array,
    u_prev: Array,
    path: ArcLengthPath,
    speed_limit: Array,
    gates: Array,
    gates_revealed: Array,
    obstacles_pos: Array,
    obstacles_inflation: Array,
    pos_limits: Array,
    drone_radius: Array,
    gate_margin: Array,
    obstacle_radius: Array,
    cost_fn: CostFunction,
    cost_inputs: dict,
    limits: ProgressLimits,
    params: dict,
    dt: float,
    disc: Discretization,
    n_samples: int,
    sigma: Array,
    sigma_dv_theta: float,
    target_ess: float,
    collision_weights: dict,
    next_gates: Array,
    next_gates_active: Array,
    gate_crossings: bool = False,
) -> tuple[Array, ...]:
    """Perform one MPPI iteration on the MPCC cost.

    Samples `n_samples` perturbed command and progress acceleration sequences around the nominal
    ones, simulates the drone and the progress states, and returns the nominal sequences updated
    with the softmin-weighted samples.

    Args:
        key: JAX PRNG key.
        x0: Current state with shape (13,).
        theta0: Current progress in meters.
        v_theta0: Current progress speed in m/s.
        U_nom: Nominal command sequence with shape (H, 4).
        dv_theta_nom: Nominal progress acceleration sequence with shape (H,).
        u_prev: Previous command with shape (4,).
        path: The path to follow.
        speed_limit: Speed profile of the path in m/s on its grid, see `speed_profile`.
        gates: Position and normal vector of every gate with shape (n_gates, 6).
        gates_revealed: Whether each gate's true pose is known, with shape (n_gates,).
        obstacles_pos: Obstacle positions with shape (n_obstacles, 3).
        obstacles_inflation: Extra obstacle radius in meters with shape (n_obstacles,), see
            `obstacle_clearance`.
        pos_limits: Lower and upper position limits with shape (2, 3).
        drone_radius: Collision radius of the drone in meters.
        gate_margin: Extra radius in meters of the drone in the gate contact check.
        obstacle_radius: Collision radius of the obstacle poles in meters.
        cost_fn: Path-following cost of one rollout, see `CostFunction`.
        cost_inputs: Weights and arrays passed on to cost_fn.
        limits: Limits of the progress states.
        params: Drone parameters of the `so_rpy_rotor_drag` model.
        dt: Integration step in seconds.
        disc: Discretization of the H steps of length dt, see `mppi/dynamics.discretize`.
        n_samples: Number of sampled sequences.
        sigma: Per-channel standard deviation of the command noise with shape (4,).
        sigma_dv_theta: Standard deviation of the progress acceleration noise.
        target_ess: Desired effective sample size as a fraction of n_samples.
        collision_weights: Obstacle and crash cost weights by name, see
            `mpcc/config.CollisionWeights`.
        next_gates: Center and unit pass direction of the next N_CHECKED_GATES gates of the
            sequence with shape (N_CHECKED_GATES, 6), see `missed_gate_mask`.
        next_gates_active: Whether each of next_gates exists with shape (N_CHECKED_GATES,).
        gate_crossings: Whether missing one of next_gates counts as a crash and passing one
            earns collision_weights["w_gate_pass"], see `gate_crossing_events`. A compile-time
            constant, so the update of controllers without the check is unchanged.

    Returns:
        - U_new: The updated command sequence with shape (H, 4).
        - dv_theta_new: The updated progress acceleration sequence with shape (H,).
        - theta_plan: Progress of the updated plan with shape (H + 1,).
        - v_theta_plan: Progress speed of the updated plan with shape (H + 1,).
        - plan_path: Path positions at the plan's progress with shape (H + 1, 3).
        - ess: Effective sample size for debugging and logging.
        - lam: The chosen softmin temperature for debugging and logging.
        - vis_pos: Positions of the visualized rollouts with shape (N_VIS_BEST + N_VIS_RANDOM,
          H + 1, 3).
        - vis_weights: Softmin weights of the visualized rollouts.
        - mean_path: Positions of the rollout of `U_new` with shape (H + 1, 3).
    """
    horizon = len(U_nom)
    key_u, key_dv = jax.random.split(key)
    sampled_actions = U_nom + sigma * jax.random.normal(key_u, (n_samples, horizon, 4))
    sampled_actions = jnp.clip(sampled_actions, *action_limits(params))
    sampled_dv_theta = dv_theta_nom + sigma_dv_theta * jax.random.normal(
        key_dv, (n_samples, horizon)
    )
    sampled_dv_theta = jnp.clip(sampled_dv_theta, -limits.dv_max, limits.dv_max)

    dts = jnp.full(horizon, dt)

    def simulate(U: Array) -> Array:
        return rollout(x0, U, params, dts, disc)

    rollouts = jax.vmap(simulate)(sampled_actions)
    theta, v_theta, dv_theta = jax.vmap(
        progress_rollout, in_axes=(None, None, 0, None, None, None, None, None, None)
    )(theta0, v_theta0, sampled_dv_theta, path, speed_limit, gates, gates_revealed, dt, limits)

    rollout_cost = partial(
        mpcc_rollout_cost,
        u_prev=u_prev,
        path=path,
        cost_fn=cost_fn,
        cost_inputs=cost_inputs,
        gates=gates,
        obstacles_pos=obstacles_pos,
        obstacles_inflation=obstacles_inflation,
        pos_limits=pos_limits,
        drone_radius=drone_radius,
        gate_margin=gate_margin,
        obstacle_radius=obstacle_radius,
        collision_weights=collision_weights,
        next_gates=next_gates,
        next_gates_active=next_gates_active,
        gate_crossings=gate_crossings,
    )
    costs = jax.vmap(rollout_cost)(rollouts, sampled_actions, theta, v_theta, dv_theta)

    lam = adaptive_lambda(costs, target_ess)
    sample_weights = jax.nn.softmax(-costs / lam)
    ess = 1 / jnp.sum(sample_weights**2)

    U_new = jnp.sum(sample_weights[:, None, None] * sampled_actions, axis=0)
    # Average the effective accelerations, so the plan matches what the progress states did
    dv_theta_new = jnp.sum(sample_weights[:, None] * dv_theta, axis=0)
    theta_plan, v_theta_plan, _ = progress_rollout(
        theta0, v_theta0, dv_theta_new, path, speed_limit, gates, gates_revealed, dt, limits
    )

    best = jax.lax.top_k(-costs, N_VIS_BEST)[1]
    strided = jnp.arange(N_VIS_RANDOM) * (n_samples // N_VIS_RANDOM)
    vis_idx = jnp.concatenate((best, strided))
    mean_path = simulate(U_new)[:, :3]

    return (
        U_new,
        dv_theta_new,
        theta_plan,
        v_theta_plan,
        path_lookup(path, theta_plan)[0],
        ess,
        lam,
        rollouts[vis_idx, :, :3],
        sample_weights[vis_idx],
        mean_path,
    )


def path_speed_profile(path: ArcLengthPath, a_lat: float, a_brake: float, v_max: float) -> Array:
    """Speed profile of a path, see `mpcc/path.speed_profile`.

    Args:
        path: The path, sampled on a uniform grid.
        a_lat: Sideways acceleration in m/s^2 allowed in turns.
        a_brake: Deceleration in m/s^2 allowed before turns.
        v_max: Speed limit in m/s on straight parts.

    Returns:
        The speed limits in m/s with the shape (N,) of the path's grid.
    """
    return speed_profile(path, a_lat, a_brake, v_max, CURVATURE_DS)


class CostFunction(Protocol):
    """Path-following cost of a single rollout, without the collision cost."""

    def __call__(
        self,
        X: Array,
        U: Array,
        u_prev: Array,
        theta: Array,
        v_theta: Array,
        dv_theta: Array,
        path: ArcLengthPath,
        cost_inputs: dict,
    ) -> Array:
        """Compute the cost.

        Args:
            X: State trajectory with shape (H + 1, 13).
            U: Control sequence with shape (H, 4).
            u_prev: Previous control input with shape (4,).
            theta: Progress trajectory with shape (H + 1,).
            v_theta: Progress speed trajectory with shape (H + 1,), zero after a crash.
            dv_theta: Progress acceleration sequence with shape (H,).
            path: The path to follow.
            cost_inputs: Weights and arrays of the objective, see `MPCCObjective.cost_inputs`.

        Returns:
            The scalar cost.
        """
        ...


class MPCCObjective(Protocol):
    """Cost and progress limits that `MPPIMPCC` optimizes.

    An objective may precompute arrays for every new path, which it then passes to its cost.
    """

    limits: ProgressLimits
    # Progress speed limit in m/s on the current path's grid, see `mpcc/path.speed_profile`
    speed_limit: Array

    @staticmethod
    def cost_fn(*args: Array) -> Array:
        """The cost of a single rollout, see `CostFunction`. Must be a static method."""
        ...

    def on_new_path(self, path: ArcLengthPath):
        """Precompute the arrays that depend on the path, called on the first path and replans."""
        ...

    def cost_inputs(self, obs: dict[str, NDArray[np.floating]]) -> dict:
        """Weights and arrays passed to cost_fn in the current control step."""
        ...

    def max_progress(self, obs: dict[str, NDArray[np.floating]]) -> float:
        """Upper bound in meters on the progress measured from the drone's position."""
        ...

    def render(self, sim: Sim, progress: float):
        """Draw the objective's geometry, e.g. a tunnel around the path.

        Args:
            sim: The simulation whose viewer is drawn into.
            progress: The drone's measured progress along the path in meters.
        """
        ...


class ContouringObjective:
    """The MPCC cost of `mpcc/cost.py` with progress limits and a speed profile."""

    def __init__(self, params: ContouringParams):
        """Initialize the objective without a path.

        Args:
            params: The controller's parameters: weights, progress limits and speed profile.
        """
        self._params = params
        self._weights = weights_dict(params.weights)
        self.limits = ProgressLimits(**dataclasses.asdict(params.limits))
        self.speed_limit = None

    @staticmethod
    def cost_fn(
        X: Array,
        U: Array,
        u_prev: Array,
        theta: Array,
        v_theta: Array,
        dv_theta: Array,
        path: ArcLengthPath,
        cost_inputs: dict,
    ) -> Array:
        """`mpcc_cost` with the gate positions and weights taken from cost_inputs."""
        return mpcc_cost(
            X,
            U,
            u_prev,
            theta,
            v_theta,
            dv_theta,
            path,
            cost_inputs["gates_pos"],
            cost_inputs["weights"],
        )

    def on_new_path(self, path: ArcLengthPath):
        """Compute the path's speed profile."""
        params = self._params
        self.speed_limit = path_speed_profile(path, params.a_lat, params.a_brake, self.limits.v_max)

    def cost_inputs(self, obs: dict[str, NDArray[np.floating]]) -> dict:
        """Gate positions, for the higher contour weight near gates, and the weights."""
        return {"gates_pos": jnp.asarray(obs["gates_pos"]), "weights": self._weights}

    def max_progress(self, obs: dict[str, NDArray[np.floating]]) -> float:
        """No bound on the measured progress."""
        return float("inf")

    def render(self, sim: Sim, progress: float):
        """Nothing to draw beyond the path."""


def next_gates(
    obs: dict[str, NDArray[np.floating]], gates_normal: NDArray[np.floating]
) -> tuple[Array, Array]:
    """The next N_CHECKED_GATES gates of the sequence, as `gate_crossing_events` takes them.

    Args:
        obs: The current observation of the environment.
        gates_normal: Normal of every gate with shape (n_gates, 3).

    Returns:
        - Center and unit pass direction of each gate with shape (N_CHECKED_GATES, 6), zeros past
          the end of the sequence.
        - Whether each gate exists with shape (N_CHECKED_GATES,).
    """
    gates = np.zeros((N_CHECKED_GATES, 6))
    active = np.zeros(N_CHECKED_GATES, dtype=bool)
    n_passed = int(obs["n_gates_passed"])
    for k in range(N_CHECKED_GATES):
        index = n_passed + k
        if index >= len(obs["gate_sequence"]):
            break
        gate = int(obs["gate_sequence"][index])
        direction = gates_normal[gate] * obs["gate_sequence_direction"][index]
        gates[k] = np.concatenate((obs["gates_pos"][gate], direction))
        active[k] = True
    # Unused entries get a valid direction, so the plane's axes stay defined
    gates[~active, 3] = 1.0
    return jnp.asarray(gates, dtype=jnp.float32), jnp.asarray(active)


class PlannedPath:
    """The path, the progress and the plan of `MPPIMPCC` in the form `Visualizer` draws.

    Implements `mppi/visualization.TrackedPath`. Its path window is the part of the path that the
    last plan's progress states cover.
    """

    def __init__(self, reference: ProgressReference):
        """Initialize with the first path and zero progress.

        Args:
            reference: The path to follow.
        """
        self.reference = reference
        self.progress = 0.0
        self._window = np.zeros((0, 4))

    def update(
        self,
        reference: ProgressReference,
        progress: float,
        plan_pos: NDArray[np.floating],
        plan_progress: NDArray[np.floating],
    ):
        """Store the current path, the measured progress and the step's plan.

        Args:
            reference: The path to follow.
            progress: The drone's measured progress in meters.
            plan_pos: Path points at the planned progress with shape (H + 1, 3).
            plan_progress: Planned progress in meters with shape (H + 1,).
        """
        self.reference = reference
        self.progress = progress
        self._window = np.column_stack((plan_pos, plan_progress - progress))

    def path_window(self) -> NDArray[np.floating]:
        """The part of the path covered by the last plan.

        Returns:
            (H + 1, 4) positions and their progress relative to the measured progress in meters.
        """
        return self._window


class MPPIMPCC:
    """MPPI on the contouring cost using the collective thrust and attitude interface.

    Holds the optimizer state between control steps. Controllers wrap it with their planner.
    """

    def __init__(
        self,
        obs: dict[str, NDArray[np.floating]],
        config: dict,
        planner: PathPlanner,
        objective: MPCCObjective,
        horizon: int,
        collision: CollisionWeights,
        sampling: SamplingParams,
        visualization: VisualizationParams,
        carry_window: tuple[float, float] | None = None,
        gate_margin: float = 0.0,
        progress_window: tuple[float, float] = PROGRESS_WINDOW,
        gate_crossings: bool = False,
    ):
        """Initialize the optimizer and compile the update.

        Args:
            obs: The initial observation of the environment's state.
            config: The race configuration.
            planner: Planner of the path to follow.
            objective: Cost and progress limits to optimize.
            horizon: Number of planning steps of length 1 / config.env.freq.
            collision: Obstacle and crash cost weights.
            sampling: Number of samples and noise levels of the MPPI update.
            visualization: What `render` draws, see `mppi/visualization.Visualizer`.
            carry_window: (behind, ahead) window in meters around the old progress in which the
                progress is searched on a re-planned path that does not start at the drone. None
                searches the whole path, which can jump to another section where the track
                crosses itself.
            gate_margin: Extra radius in meters of the drone in the rollouts' gate contact check.
                The check uses the drone's collision sphere, while the simulator collides the
                drone's box, whose corners reach further.
            progress_window: (behind, ahead) window in meters around the predicted progress in
                which the drone's progress is measured every step.
            gate_crossings: Whether crossing the plane of one of the next gates outside its
                opening counts as a crash in the rollouts, and passing it through the opening
                earns collision.w_gate_pass, see `gate_crossing_events`.
        """
        self._dt = 1 / config.env.freq
        self._horizon = horizon
        self._progress_window = progress_window
        self._n_samples = sampling.n_samples
        self._sigma = sampling.sigma
        self._sigma_dv_theta = sampling.sigma_dv_theta
        self._target_ess = sampling.target_ess
        self._params = load_params(Dynamics.so_rpy_rotor_drag, config.sim.drone)
        self._disc = discretize(self._params, np.full(self._horizon, self._dt))
        # The thrust is not observed, so it is estimated by passing the commands through the lag.
        # The drone starts on the ground with the motors off.
        self._thrust = 0.0

        limits = config.env.track.safety_limits
        margin_low = np.array([POS_LIMIT_MARGIN, POS_LIMIT_MARGIN, 0.0])
        self._pos_limits = jnp.array(
            [
                np.asarray(limits.pos_limit_low) + margin_low,
                np.asarray(limits.pos_limit_high) - POS_LIMIT_MARGIN,
            ]
        )
        self._ground_pos_limits = self._pos_limits.at[0, 2].set(-jnp.inf)
        self._takeoff_height = float(obs["pos"][2]) + TAKEOFF_CLIMB
        self._airborne = False
        self._drone_radius = jnp.float32(drone_collision_radius(config.sim.drone))
        self._gate_margin = jnp.float32(gate_margin)
        self._carry_window = carry_window
        self._obstacle_radius = jnp.float32(obstacle_radius())
        self._obstacle_uncertainty = obstacle_position_uncertainty(config)

        self._planner = planner
        self._objective = objective
        self._reference, _ = self._planner.plan(obs)
        self._path = path_from_reference(self._reference)
        self._objective.on_new_path(self._path)

        # The collision weights are compile-time constants: as traced inputs, they change the
        # rounding of the costs, and the closed loop amplifies that to different flights
        self._update = jax.jit(
            partial(
                mppi_mpcc_update,
                collision_weights=dataclasses.asdict(collision),
                gate_crossings=gate_crossings,
            ),
            static_argnames=("n_samples", "cost_fn"),
        )
        self._key = jax.random.key(0)
        # Warm start: hold hover thrust with level attitude, at zero progress speed
        self._U_nom = jnp.tile(
            jnp.array([0.0, 0.0, 0.0, hover_thrust(self._params)]), (self._horizon, 1)
        )
        self._dv_theta_nom = jnp.zeros(self._horizon)
        self._u_prev = self._U_nom[0]
        self._theta_pred = closest_progress(self._reference, obs["pos"])
        self._v_theta_pred = 0.0
        self._finished = False

        # Drawn with the visualization of `attitude_mppi.py`, only when rendering is on
        self._render = bool(config.sim.render)
        self._planned_path = PlannedPath(self._reference)
        self._visualizer = Visualizer(
            config.sim,
            gate_geometry(),
            float(self._drone_radius + self._obstacle_radius),
            self._planned_path,
            show_rollouts=visualization.rollouts,
            show_perception=visualization.perception,
        )

        # Warm-up call so the jit compilation happens here and not in the first control step
        self._run_update(self._key, obs, self._theta_pred)

    def _state(self, obs: dict[str, NDArray[np.floating]]) -> Array:
        """Convert an observation to the planning state [pos, rpy, vel, drpy, thrust]."""
        rpy = R.from_quat(obs["quat"]).as_euler("xyz")
        # The model uses roll/pitch/yaw rates, the observation gives the body angular velocity
        drpy = ang_vel2rpy_rates(obs["quat"], obs["ang_vel"])
        return jnp.asarray(
            np.concatenate((obs["pos"], rpy, obs["vel"], drpy, [self._thrust])), dtype=jnp.float32
        )

    def _run_update(self, key: Array, obs: dict[str, NDArray[np.floating]], theta0: float) -> tuple:
        """Run one MPPI iteration from the current observation."""
        # The gate normal is the gate's local x-axis in the world frame
        gates_normal = R.from_quat(obs["gates_quat"]).apply([1, 0, 0])
        gates, gates_active = next_gates(obs, gates_normal)
        return self._update(
            key,
            self._state(obs),
            jnp.float32(theta0),
            jnp.float32(self._v_theta_pred),
            self._U_nom,
            self._dv_theta_nom,
            self._u_prev,
            self._path,
            self._objective.speed_limit,
            jnp.asarray(np.hstack((obs["gates_pos"], gates_normal))),
            jnp.asarray(obs["gates_visited"]),
            jnp.asarray(obs["obstacles_pos"]),
            jnp.asarray(
                np.where(obs["obstacles_visited"], 0.0, self._obstacle_uncertainty),
                dtype=jnp.float32,
            ),
            self._rollout_pos_limits(),
            self._drone_radius,
            self._gate_margin,
            self._obstacle_radius,
            self._objective.cost_fn,
            self._objective.cost_inputs(obs),
            self._objective.limits,
            self._params,
            self._dt,
            self._disc,
            self._n_samples,
            self._sigma,
            self._sigma_dv_theta,
            self._target_ess,
            next_gates=gates,
            next_gates_active=gates_active,
        )

    def _update_airborne(self, obs: dict[str, NDArray[np.floating]]):
        """Mark the drone airborne once it is TAKEOFF_CLIMB above its start; it stays airborne."""
        self._airborne = self._airborne or float(obs["pos"][2]) > self._takeoff_height

    def _rollout_pos_limits(self) -> Array:
        """Position limits of the rollouts' crash check, without the floor before takeoff."""
        return self._pos_limits if self._airborne else self._ground_pos_limits

    def _replace_path(self, obs: dict[str, NDArray[np.floating]], reference: ProgressReference):
        """Switch to the planner's new path and move the progress states onto it.

        The command sequence is kept as warm start, since it is still physically sensible.

        Args:
            obs: The current observation of the environment.
            reference: The planner's new path.
        """
        new_path = path_from_reference(reference)
        if self._planner.starts_at_drone:
            # The path starts at the drone, moving along its first tangent
            self._theta_pred = 0.0
            speed_along_path = float(np.dot(obs["vel"], np.asarray(new_path.tangents[0])))
            v_theta_max = self._objective.limits.v_max
            self._v_theta_pred = float(np.clip(speed_along_path, 0.0, v_theta_max))
        else:
            self._theta_pred = carry_progress(
                self._path, self._theta_pred, reference, self._carry_window
            )
        self._reference = reference
        self._path = new_path
        self._objective.on_new_path(new_path)

    def compute_control(self, obs: dict[str, NDArray[np.floating]]) -> NDArray[np.floating]:
        """Compute the next roll, pitch, yaw and collective thrust command.

        Args:
            obs: The current observation of the environment.

        Returns:
            The command [roll, pitch, yaw, thrust] as a numpy array.
        """
        reference, changed = self._planner.plan(obs)
        if changed:
            self._replace_path(obs, reference)
        self._update_airborne(obs)

        # Measure the progress near the one predicted by the last plan
        theta0 = closest_progress(
            self._reference, obs["pos"], self._theta_pred, self._progress_window
        )
        theta0 = min(theta0, self._objective.max_progress(obs))
        if theta0 >= self._reference.length:
            self._finished = True
        tangent = np.asarray(path_lookup(self._path, jnp.float32(theta0))[1])
        speed_along_path = max(float(np.dot(obs["vel"], tangent)), 0.0)
        self._v_theta_pred = min(
            self._v_theta_pred, speed_along_path + self._objective.limits.slack
        )

        self._key, subkey = jax.random.split(self._key)
        action = self._update_and_act(subkey, obs, theta0)
        # Propagate the thrust estimate with the model's first-order lag over one step
        self._thrust += float(self._disc.thrust_gain[0]) * (float(action[3]) - self._thrust)
        return action

    def _update_and_act(
        self, key: Array, obs: dict[str, NDArray[np.floating]], theta0: float
    ) -> NDArray[np.floating]:
        """Run the MPPI update, keep its plan as the next warm start and return the action.

        Args:
            key: JAX PRNG key of this step.
            obs: The current observation of the environment.
            theta0: The drone's measured progress in meters.

        Returns:
            The command [roll, pitch, yaw, thrust] to apply now.
        """
        (
            U_new,
            dv_theta_new,
            theta_plan,
            v_theta_plan,
            plan_path,
            _,
            _,
            vis_pos,
            vis_weights,
            mean_path,
        ) = self._run_update(key, obs, theta0)
        if self._render:
            self._planned_path.update(
                self._reference, theta0, np.asarray(plan_path), np.asarray(theta_plan)
            )
            self._visualizer.update(obs, RolloutPreview(vis_pos, vis_weights, mean_path))

        self._u_prev = U_new[0]
        self._theta_pred = float(theta_plan[1])
        self._v_theta_pred = float(v_theta_plan[1])
        # Shift by one step for the next call and repeat the last input to fill the end
        self._U_nom = jnp.concatenate((U_new[1:], U_new[-1:]))
        self._dv_theta_nom = jnp.concatenate((dv_theta_new[1:], dv_theta_new[-1:]))
        # Only the first input is applied, the rest is re-planned at the next step
        return np.asarray(U_new[0], dtype=np.float32)

    def is_finished(self, obs: dict[str, NDArray[np.floating]]) -> bool:
        """Check whether the path's end is reached or all gates are passed.

        Args:
            obs: The current observation of the environment.

        Returns:
            True if the controller is finished, False otherwise.
        """
        return self._finished or int(obs["n_gates_passed"]) == len(obs["gate_sequence"])

    def render(self, sim: Sim):
        """Draw the path, its planned part, the progress, and what `visualization` selects.

        Items that no longer fit into the viewer's scene are skipped, the rollouts first.
        """
        self._visualizer.draw(sim)
        self._objective.render(sim, self._planned_path.progress)
