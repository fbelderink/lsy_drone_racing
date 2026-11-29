"""Sampling-based MPC (MPPI) with the contouring cost (MPCC) of `mpcc/cost.py`.

The path to follow comes from any planner implementing `planner/interface.py`, so this module
does not depend on how the path is generated. The cost and the limits of the progress states come
from an objective (`MPCCObjective`): `ContouringObjective` here for the cost of `mpcc/cost.py`, and
`mpcc/cost_pp.CorridorObjective` for MPCC++.

Instead of tracking a time-indexed reference, the controller samples a virtual progress
acceleration dv_theta next to the commands, so it chooses itself how fast to move along the planned
path. The progress theta of the first state is measured by projecting the drone onto the path every
step, so replans that change the path's arc length need no extra handling.

The rollouts use the `so_rpy_rotor_drag` model of `attitude_mppi.py`, and its state and input
conventions:

    x = [pos(3), rpy(3), vel(3), drpy(3), thrust(1)]  (thrust is the lagged collective thrust in N)
    u = [roll, pitch, yaw, thrust]  (thrust is the commanded total collective thrust in N)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, Any, Protocol

import jax
import jax.numpy as jnp
import numpy as np
from crazyflow.dynamics import Dynamics, load_params
from crazyflow.dynamics.utils.rotation import ang_vel2rpy_rates
from crazyflow.sim.visualize import draw_line, draw_points
from scipy.spatial.transform import Rotation as R

from lsy_drone_racing.control.attitude_mppi import (
    adaptive_lambda,
    discretize,
    rollout,
    speed_to_rgba,
)
from lsy_drone_racing.control.mpcc.cost import (
    MPCC_WEIGHTS,
    ProgressLimits,
    mpcc_cost,
    progress_step,
)
from lsy_drone_racing.control.mpcc.path import (
    carry_progress,
    path_from_reference,
    path_lookup,
    profile_lookup,
    speed_profile,
)
from lsy_drone_racing.control.utils.collision import (
    GATE_INNER_HALF_WIDTH,
    gate_contact,
    obstacle_clearance,
    obstacle_position_uncertainty,
)
from lsy_drone_racing.control.utils.utils import drone_collision_radius, obstacle_radius

if TYPE_CHECKING:
    from collections.abc import Mapping

    from crazyflow import Sim
    from jax import Array
    from numpy.typing import NDArray

    from lsy_drone_racing.control.mpcc.path import ArcLengthPath
    from lsy_drone_racing.control.planner.interface import PathPlanner

V_THETA_MAX = 15.0  # Maximum progress speed in m/s
# Progress speed cap where the path comes within SLOW_RADIUS (horizontally, in meters) of a gate
# whose true pose is not revealed yet. The pose is revealed at 0.7 m, and arriving slowly leaves
# time to correct towards it.
V_THETA_SLOW = 2
SLOW_RADIUS = 1.0
DV_THETA_MAX = 12.0  # Maximum magnitude of the progress acceleration in m/s^2
# Speed profile of the progress, see `mpcc/path.speed_profile`: sideways acceleration in m/s^2 in
# turns, v <= sqrt(A_LAT_MAX / k) for the path's curvature k, and deceleration in m/s^2 before them.
# Both are below the ~15.6 m/s^2 the drone can produce sideways while holding its altitude, leaving
# room for tracking errors.
A_LAT_MAX = 12.0
A_BRAKE = 6.0
CURVATURE_DS = 0.05  # Arc length in meters over which the curvature is measured
PROGRESS_WINDOW = (0.2, 0.2)  # (behind, ahead) in meters around the predicted progress to search
# How much faster in m/s than the drone's own speed along the path the progress may start a step.
# The progress speed is a state that only changes by DV_THETA_MAX, so without this bound it can run
# ahead of the drone and leave every sampled rollout with a reference far ahead of it.
V_THETA_SLACK = 1.0
# Integrator of the rollouts, see `attitude_mppi.dynamics_step`: exact discretization of the
# attitude and thrust dynamics, which is stable for any step length
INTEGRATOR = "exact"

# Obstacle and crash cost, after Williams et al., "Model Predictive Path Integral Control using
# Covariance Variable Importance Sampling", 2015: w_obs * exp(-d^2 / (2 sigma^2)) on the clearance d
# to the nearest obstacle, and w_crash for every step after a crash.
COLLISION_WEIGHTS = {
    # Obstacle cost at zero clearance. Kept small: the planned path keeps only about 0.1 m of
    # clearance from obstacles, and a strong cost there makes hovering cheaper than progressing.
    "w_obs": 30.0,
    "obstacle_sigma": 0.1,  # Decay length in meters of the obstacle cost
    "w_crash": 3000.0,  # Cost per step from the first crash to the end of the horizon
    # Reward for passing one of the next gates through its opening, see `gate_pass_reward`. Only
    # used by controllers that check gate crossings (`MPPIMPCC(gate_crossings=True)`).
    "w_gate_pass": 0.0,
}
# Clearance in meters to an obstacle below which a rollout counts as crashed. Without it the
# optimizer plans to graze poles, and the model's prediction error then turns that into contact.
OBSTACLE_CRASH_MARGIN = 0.02
# Distance in meters inside the safety limits (`env.track.safety_limits`) beyond which a rollout
# counts as crashed. The real environment ends the episode at the limits, and the model's
# prediction error otherwise carries the drone past them in tight turns next to the limits. The
# floor keeps no margin, since the drone starts on it.
POS_LIMIT_MARGIN = 0.05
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
        weights: Cost weights, see `COLLISION_WEIGHTS`.

    Returns:
        The scalar cost.
    """
    # Clipped so the cost does not fall again inside an obstacle
    d = jnp.maximum(clearance, 0.0)
    obstacle_cost = jnp.sum(jnp.exp(-0.5 * d**2 / weights["obstacle_sigma"] ** 2))
    return weights["w_obs"] * obstacle_cost + weights["w_crash"] * jnp.sum(crashed)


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
        path_xy = path_lookup(path, carry[0])[0][:2]
        gate_xy_distance = jnp.linalg.norm(gates[:, :2] - path_xy, axis=-1)
        near_unrevealed = jnp.any((gate_xy_distance < SLOW_RADIUS) & ~gates_revealed)
        v_theta_max = jnp.where(near_unrevealed, limits.v_slow, limits.v_max)
        v_theta_max = jnp.minimum(v_theta_max, profile_lookup(speed_limit, path.length, carry[0]))
        theta_next, v_theta_next = progress_step(*carry, dv, dt, path.length, v_theta_max)
        return (theta_next, v_theta_next), (theta_next, v_theta_next)

    _, (theta, v_theta) = jax.lax.scan(step_fn, (theta0, v_theta0), dv_theta)
    theta = jnp.concatenate((theta0[None], theta))
    v_theta = jnp.concatenate((v_theta0[None], v_theta))
    return theta, v_theta, jnp.diff(v_theta) / dt


N_VIS_BEST = 10  # lowest-cost rollouts that are drawn
N_VIS_RANDOM = 30  # additional evenly strided rollouts that are drawn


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
    disc: dict,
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
        disc: Discretization of the H steps of length dt, see `attitude_mppi.discretize`.
        n_samples: Number of sampled sequences.
        sigma: Per-channel standard deviation of the command noise with shape (4,).
        sigma_dv_theta: Standard deviation of the progress acceleration noise.
        target_ess: Desired effective sample size as a fraction of n_samples.
        collision_weights: Obstacle and crash cost weights, see `COLLISION_WEIGHTS`.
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
    sampled_actions = jnp.clip(
        sampled_actions,
        jnp.array([-1.0, -1.0, -1.0, 4 * params["thrust_min"]]),
        jnp.array([1.0, 1.0, 1.0, 4 * params["thrust_max"]]),
    )
    sampled_dv_theta = dv_theta_nom + sigma_dv_theta * jax.random.normal(
        key_dv, (n_samples, horizon)
    )
    sampled_dv_theta = jnp.clip(sampled_dv_theta, -limits.dv_max, limits.dv_max)

    dts = jnp.full(horizon, dt)

    def simulate(U: Array) -> Array:
        return rollout(x0, U, params, dts, disc, INTEGRATOR)

    rollouts = jax.vmap(simulate)(sampled_actions)
    theta, v_theta, dv_theta = jax.vmap(
        progress_rollout, in_axes=(None, None, 0, None, None, None, None, None, None)
    )(theta0, v_theta0, sampled_dv_theta, path, speed_limit, gates, gates_revealed, dt, limits)

    def rollout_cost(X: Array, U: Array, theta: Array, v_theta: Array, dv_theta: Array) -> Array:
        radius = drone_radius + obstacle_radius
        clearance = obstacle_clearance(X[:, :3], obstacles_pos, obstacles_inflation, radius)
        crashed = crash_mask(
            X[:, :3],
            clearance - OBSTACLE_CRASH_MARGIN,
            gates,
            pos_limits,
            drone_radius + gate_margin,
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


def path_speed_profile(
    path: ArcLengthPath,
    a_lat: float = A_LAT_MAX,
    a_brake: float = A_BRAKE,
    v_max: float = V_THETA_MAX,
) -> Array:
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

    def render(self, sim: Sim):
        """Draw the objective's geometry, e.g. a tunnel around the path."""
        ...


@dataclass(frozen=True)
class ContouringParams:
    """Tunable parameters of `ContouringObjective`, by default the module's constants.

    Attributes:
        weights: Cost weights, see `mpcc/cost.MPCC_WEIGHTS`.
        limits: Limits of the progress states.
        a_lat: Sideways acceleration in m/s^2 of the speed profile in turns, see `A_LAT_MAX`.
        a_brake: Deceleration in m/s^2 of the speed profile before turns, see `A_BRAKE`.
        collision_weights: Obstacle and crash cost weights, see `COLLISION_WEIGHTS`.
    """

    weights: dict = field(default_factory=lambda: dict(MPCC_WEIGHTS))
    limits: ProgressLimits = ProgressLimits(
        v_max=V_THETA_MAX, dv_max=DV_THETA_MAX, v_slow=V_THETA_SLOW, slack=V_THETA_SLACK
    )
    a_lat: float = A_LAT_MAX
    a_brake: float = A_BRAKE
    collision_weights: dict = field(default_factory=lambda: dict(COLLISION_WEIGHTS))

    @classmethod
    def from_overrides(cls, overrides: Mapping[str, Any]) -> ContouringParams:
        """The default parameters with some of them replaced.

        The cost weights keep the types of the defaults, so that new values do not recompile the
        jitted MPPI update. The collision weights are compile-time constants of `MPPIMPCC`.

        Args:
            overrides: New values by name: any key of `MPCC_WEIGHTS` ("r_du" as a sequence of 4
                values), any field of `ProgressLimits`, "a_lat", "a_brake", "w_obs", "w_crash" and
                "w_gate_pass".

        Returns:
            The parameters.

        Raises:
            KeyError: If a name is none of the above.
        """
        defaults = cls()
        weights, collision_weights = dict(defaults.weights), dict(defaults.collision_weights)
        limits, speed_profile_args = defaults.limits, {}
        for name, value in overrides.items():
            if name in ("w_obs", "w_crash", "w_gate_pass"):
                collision_weights[name] = float(value)
            elif name in ("a_lat", "a_brake"):
                speed_profile_args[name] = float(value)
            elif name in ProgressLimits._fields:
                limits = limits._replace(**{name: float(value)})
            elif name == "r_du":
                weights["r_du"] = jnp.asarray(value, dtype=MPCC_WEIGHTS["r_du"].dtype)
            elif name in weights:
                weights[name] = float(value)
            else:
                raise KeyError(f"Unknown MPCC parameter: {name}")
        return cls(weights, limits, collision_weights=collision_weights, **speed_profile_args)


class ContouringObjective:
    """The MPCC cost of `mpcc/cost.py` with progress limits and a speed profile."""

    def __init__(self, params: ContouringParams | None = None):
        """Initialize the objective without a path.

        Args:
            params: Weights, progress limits and speed profile, the defaults if None.
        """
        self._params = ContouringParams() if params is None else params
        self.limits = self._params.limits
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
        self.speed_limit = path_speed_profile(
            path, params.a_lat, params.a_brake, params.limits.v_max
        )

    def cost_inputs(self, obs: dict[str, NDArray[np.floating]]) -> dict:
        """Gate positions, for the higher contour weight near gates, and the weights."""
        return {"gates_pos": jnp.asarray(obs["gates_pos"]), "weights": self._params.weights}

    def max_progress(self, obs: dict[str, NDArray[np.floating]]) -> float:
        """No bound on the measured progress."""
        return float("inf")

    def render(self, sim: Sim):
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


@dataclass(frozen=True)
class SamplingParams:
    """How `MPPIMPCC` samples the command and progress sequences.

    Attributes:
        n_samples: Number of sampled sequences per control step.
        sigma_roll_pitch: Standard deviation of the roll and pitch command noise in rad.
        sigma_thrust: Standard deviation of the collective thrust command noise in N.
        sigma_dv_theta: Standard deviation of the progress acceleration noise in m/s^2.
        target_ess: Desired effective sample size as a fraction of n_samples, which sets the
            softmin temperature, see `attitude_mppi.adaptive_lambda`.
    """

    n_samples: int = 2048
    sigma_roll_pitch: float = 0.3
    sigma_thrust: float = 0.1
    sigma_dv_theta: float = 2.0
    target_ess: float = 0.05

    @property
    def sigma(self) -> Array:
        """Command noise per channel (roll, pitch, yaw, thrust) with shape (4,).

        The yaw is not sampled: all samples keep the nominal yaw command.
        """
        return jnp.array([self.sigma_roll_pitch, self.sigma_roll_pitch, 0.0, self.sigma_thrust])


class MPPIMPCC:
    """MPPI on the contouring cost using the collective thrust and attitude interface.

    Holds the optimizer state between control steps. Controllers wrap it with their planner.
    """

    def __init__(
        self,
        obs: dict[str, NDArray[np.floating]],
        config: dict,
        planner: PathPlanner,
        objective: MPCCObjective | None = None,
        carry_window: tuple[float, float] | None = None,
        gate_margin: float = 0.0,
        progress_window: tuple[float, float] = PROGRESS_WINDOW,
        horizon: int = 25,
        collision_weights: dict = COLLISION_WEIGHTS,
        gate_crossings: bool = False,
        sampling: SamplingParams = SamplingParams(),
    ):
        """Initialize the optimizer and compile the update.

        Args:
            obs: The initial observation of the environment's state.
            config: The race configuration.
            planner: Planner of the path to follow.
            objective: Cost and progress limits to optimize, `ContouringObjective` if None.
            carry_window: (behind, ahead) window in meters around the old progress in which the
                progress is searched on a re-planned path that does not start at the drone. None
                searches the whole path, which can jump to another section where the track
                crosses itself.
            gate_margin: Extra radius in meters of the drone in the rollouts' gate contact check.
                The check uses the drone's collision sphere, while the simulator collides the
                drone's box, whose corners reach further.
            progress_window: (behind, ahead) window in meters around the predicted progress in
                which the drone's progress is measured every step.
            horizon: Number of planning steps of length 1 / config.env.freq.
            collision_weights: Obstacle and crash cost weights, see `COLLISION_WEIGHTS`.
            gate_crossings: Whether crossing the plane of one of the next gates outside its
                opening counts as a crash in the rollouts, and passing it through the opening
                earns collision_weights["w_gate_pass"], see `gate_crossing_events`.
            sampling: Number of samples and noise levels of the MPPI update.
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
        # Hover command, inverted from force = acc_coef + cmd_f_coef * cmd
        self._hover_thrust = float(
            (self._params["mass"] * -self._params["gravity_vec"][-1] - self._params["acc_coef"])
            / self._params["cmd_f_coef"]
        )

        limits = config.env.track.safety_limits
        margin_low = np.array([POS_LIMIT_MARGIN, POS_LIMIT_MARGIN, 0.0])
        self._pos_limits = jnp.array(
            [
                np.asarray(limits.pos_limit_low) + margin_low,
                np.asarray(limits.pos_limit_high) - POS_LIMIT_MARGIN,
            ]
        )
        self._drone_radius = jnp.float32(drone_collision_radius(config.sim.drone))
        self._gate_margin = jnp.float32(gate_margin)
        self._carry_window = carry_window
        self._obstacle_radius = jnp.float32(obstacle_radius())
        self._obstacle_uncertainty = obstacle_position_uncertainty(config)

        self._planner = planner
        self._objective = ContouringObjective() if objective is None else objective
        self._reference = self._planner.plan(obs)
        self._path = path_from_reference(self._reference)
        self._objective.on_new_path(self._path)
        self._path_version = self._reference._version

        # The collision weights are compile-time constants: as traced inputs, they change the
        # rounding of the costs, and the closed loop amplifies that to different flights
        self._update = jax.jit(
            partial(
                mppi_mpcc_update, collision_weights=collision_weights, gate_crossings=gate_crossings
            ),
            static_argnames=("n_samples", "cost_fn"),
        )
        self._key = jax.random.key(0)
        # Warm start: hold hover thrust with level attitude, at zero progress speed
        self._U_nom = jnp.tile(jnp.array([0.0, 0.0, 0.0, self._hover_thrust]), (self._horizon, 1))
        self._dv_theta_nom = jnp.zeros(self._horizon)
        self._u_prev = self._U_nom[0]
        self._theta_pred = self._reference.get_progress(obs["pos"])
        self._v_theta_pred = 0.0
        self._finished = False
        self._vis = None  # (plan path, plan speed, rollout positions, weights, mean path)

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
            self._pos_limits,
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

    def _replace_path(self, obs: dict[str, NDArray[np.floating]]):
        """Switch to the planner's new path and move the progress states onto it.

        The command sequence is kept as warm start, since it is still physically sensible.
        """
        new_path = path_from_reference(self._reference)
        if self._planner.starts_at_drone:
            # The path starts at the drone, moving along its first tangent
            self._theta_pred = 0.0
            speed_along_path = float(np.dot(obs["vel"], np.asarray(new_path.tangents[0])))
            v_theta_max = self._objective.limits.v_max
            self._v_theta_pred = float(np.clip(speed_along_path, 0.0, v_theta_max))
        else:
            self._theta_pred = carry_progress(
                self._path, self._theta_pred, self._reference, self._carry_window
            )
        self._path = new_path
        self._objective.on_new_path(new_path)
        self._path_version = self._reference._version

    def compute_control(self, obs: dict[str, NDArray[np.floating]]) -> NDArray[np.floating]:
        """Compute the next roll, pitch, yaw and collective thrust command.

        Args:
            obs: The current observation of the environment.

        Returns:
            The command [roll, pitch, yaw, thrust] as a numpy array.
        """
        # The planner may update the reference in place, so the old path is taken from self._path
        self._reference = self._planner.plan(obs)
        if self._reference._version != self._path_version:
            self._replace_path(obs)

        # Measure the progress near the one predicted by the last plan
        theta0 = self._reference.get_progress(
            obs["pos"], prev_progress=self._theta_pred, search_range_s=self._progress_window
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
        ) = self._run_update(subkey, obs, theta0)
        self._vis = tuple(
            np.asarray(a) for a in (plan_path, v_theta_plan, vis_pos, vis_weights, mean_path)
        )

        self._u_prev = U_new[0]
        self._theta_pred = float(theta_plan[1])
        self._v_theta_pred = float(v_theta_plan[1])
        # Shift by one step for the next call and repeat the last input to fill the end
        self._U_nom = jnp.concatenate((U_new[1:], U_new[-1:]))
        self._dv_theta_nom = jnp.concatenate((dv_theta_new[1:], dv_theta_new[-1:]))
        # Only the first input is applied, the rest is re-planned at the next step
        action = np.asarray(U_new[0], dtype=np.float32)
        # Propagate the thrust estimate with the model's first-order lag over one step
        self._thrust += float(self._disc["thrust_gain"][0]) * (float(action[3]) - self._thrust)
        return action

    def is_finished(self, obs: dict[str, NDArray[np.floating]]) -> bool:
        """Check whether the path's end is reached or all gates are passed.

        Args:
            obs: The current observation of the environment.

        Returns:
            True if the controller is finished, False otherwise.
        """
        return self._finished or int(obs["n_gates_passed"]) == len(obs["gate_sequence"])

    def render(self, sim: Sim):
        """Draw the whole path, the planned part by speed, the rollouts and the mean path."""
        if self._vis is None:
            return
        plan_path, v_theta_plan, vis_pos, vis_weights, mean_path = self._vis

        # Whole path through the remaining gates, thin and faint, drawn first so it is underneath.
        # Coarsely sampled: every segment uses one of the viewer's 1000 geoms, and the rollouts
        # already use most of them.
        whole_path = np.asarray(self._path.positions)[::40]
        draw_line(sim, whole_path, rgba=(1.0, 1.0, 1.0, 0.4), start_size=1.5, end_size=1.5)
        self._objective.render(sim)

        # Part of the path covered by the plan, colored by the planned progress speed
        colors = speed_to_rgba(v_theta_plan[:-1])
        for i in range(len(plan_path) - 1):
            draw_line(sim, plan_path[i : i + 2], rgba=colors[i], start_size=3.0, end_size=3.0)
        # Path point at the current progress
        draw_points(sim, plan_path[:1], rgba=(1.0, 0.9, 0.0, 1.0), size=0.03)

        # Rollout tree: opaque, thick and bright for high weight, faint and thin for low weight
        # (sqrt compresses the weights, which span orders of magnitude)
        w = np.sqrt(vis_weights / vis_weights.max())
        # Every 2nd step up to a horizon of 25, sparser beyond, so the rollouts stay within about
        # 520 of the viewer's 1000 geoms
        stride = max(2, self._horizon // 12)
        for pos, wi in zip(vis_pos, w):
            draw_line(
                sim,
                pos[::stride],
                rgba=(0.1, 1.0, 0.1, 0.1 + 0.9 * wi),
                start_size=1.0 + 3.0 * wi,
                end_size=1.0 + 3.0 * wi,
            )
        # Chosen mean command sequence, drawn last so it is on top
        draw_line(sim, mean_path, rgba=(1.0, 0.0, 1.0, 1.0), start_size=4.5, end_size=4.5)
        draw_points(sim, mean_path, rgba=(1.0, 0.0, 1.0, 1.0), size=0.01)
