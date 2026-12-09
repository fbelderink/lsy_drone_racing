"""Racing cost of the MPPI controller.

`trajectory_cost` scores one rollout as a weighted sum of terms, each a function in this module:

- progress along the reference path at the end of the rollout (rewarded),
- distance to the reference path (contouring),
- smoothness of the actions,
- states inside a gate's frame, and missing the next gate,
- states close to an obstacle,
- optionally, states outside a corridor around the path (`corridor_cost`).

The progress and the distance to the path are measured by following the rollout state by state
along a window of the reference path around the drone's progress. The cost depends on tunable
weights and constants, and on the sizes of the drone, the gates and the obstacles, which are
measured rather than tuned. All functions score a single rollout; scoring many samples is left to
the caller.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from lsy_drone_racing.control.mppi.config import CostConfig
from lsy_drone_racing.control.utils.utils import GateGeometry

WORLD_UP = jnp.array([0.0, 0.0, 1.0])


class CostGeometry(NamedTuple):
    """Sizes the cost needs, measured from the MuJoCo models rather than tuned."""

    drone_radius: float  # Radius in meters of the drone's collision sphere
    gate: GateGeometry  # Frame geometry of the gates
    obstacle_contact: float  # Horizontal distance in meters from a pole's axis at contact


class CheckTimes(NamedTuple):
    """Times at which the cost checks a rollout, between and at its states.

    With long steps, a rollout could pass a gate's frame or a pole between two states unseen. The
    position is therefore interpolated at S times with at most `grid.substep` between them.
    """

    step: Array  # (S,) step the time lies in
    frac: Array  # (S,) where in the step, in (0, 1]
    t: Array  # (S,) time in seconds
    dt: Array  # (S,) time in seconds since the previous check


def check_times(dts: Array, n_sub: Array) -> CheckTimes:
    """Divide every step of a grid evenly.

    Args:
        dts: Step lengths with shape (H,).
        n_sub: Number of checks per step (concrete integers) with shape (H,).

    Returns:
        The S = sum(n_sub) check times.
    """
    step = np.repeat(np.arange(len(n_sub)), n_sub)
    frac = np.concatenate([np.arange(1, n + 1) / n for n in n_sub]).astype(np.float32)
    t_start = jnp.cumsum(dts) - dts
    return CheckTimes(
        step=jnp.asarray(step),
        frac=jnp.asarray(frac),
        t=t_start[step] + frac * dts[step],
        dt=dts[step] / jnp.asarray(n_sub)[step],
    )


def interpolate_positions(X: Array, dts: Array, ct: CheckTimes) -> Array:
    """Positions of a rollout at the check times, by cubic Hermite interpolation.

    Args:
        X: State trajectory with shape (H + 1, 13).
        dts: Step lengths with shape (H,).
        ct: The check times.

    Returns:
        The initial position followed by the positions at the check times, (S + 1, 3).
    """
    f = ct.frac[:, None]
    h = dts[ct.step][:, None]
    p0, p1 = X[ct.step, :3], X[ct.step + 1, :3]
    v0, v1 = X[ct.step, 6:9], X[ct.step + 1, 6:9]
    pos = (
        (1 + 2 * f) * (1 - f) ** 2 * p0
        + f * (1 - f) ** 2 * h * v0
        + f**2 * (3 - 2 * f) * p1
        + f**2 * (f - 1) * h * v1
    )
    return jnp.vstack((X[:1, :3], pos))


def trajectory_cost(
    X: Array,
    U: Array,
    u_prev: Array,
    gates: Array,
    target_gates: Array,
    path_window: Array,
    obstacles_pos: Array,
    obstacles_inflation: Array,
    sigma: Array,
    cc: CostConfig,
    cg: CostGeometry,
    dts: Array,
    ct: CheckTimes,
    dt_control: float,
    max_speed: float,
    progress_behind: float,
    path_reach: tuple[int, int],
    corridor: "Corridor | None" = None,
) -> Array:
    """Cost of a single rollout: the weighted sum of the terms in this module.

    Args:
        X: State trajectory with shape (H + 1, 13).
        U: Action sequence with shape (H, 4).
        u_prev: Last applied action with shape (4,), for the smoothness of the first action.
        gates: Position and normal vector of every gate with shape (n_gates, 6), or (n_gates, 7)
            with the margin of every gate's frame, see `gate_frame_cost`.
        target_gates: The next gates of the race with shape (n, 7), see `gate_miss_cost`.
        path_window: Points of the reference path around the drone's progress with shape (P, 4):
            positions and their progress relative to the drone's, in meters.
        obstacles_pos: Observed obstacle positions with shape (n_obstacles, 3).
        obstacles_inflation: Largest offset in meters of every obstacle from its observed position
            with shape (n_obstacles,), 0 once its true position is revealed.
        sigma: Per-channel standard deviation of the sampling noise with shape (4,), the scale of
            the smoothness cost.
        cc: Weights and tunable constants of the cost.
        cg: Sizes of the drone, the gates and the obstacles.
        dts: Step lengths with shape (H,).
        ct: Times at which the rollout is checked.
        dt_control: Control period in seconds. A running cost that lasts this long counts once, so
            the weights do not depend on the spacing of the checks.
        max_speed: Largest progress in m/s of a rollout.
        progress_behind: Largest step back in meters of the progress from one state to the next.
        path_reach: Number of window points a check can reach behind and ahead of the previous one.
        corridor: The tunnel around the path window, None without the corridor cost.

    Returns:
        The scalar cost.
    """
    # Positions of the rollout at the check times
    pos = interpolate_positions(X, dts, ct)
    path_s, path_dist_sq = _track_path(
        pos, path_window, progress_behind, max_speed * ct.dt, *path_reach
    )
    return tracked_cost(
        pos,
        U,
        path_s,
        path_dist_sq,
        u_prev=u_prev,
        gates=gates,
        target_gates=target_gates,
        obstacles_pos=obstacles_pos,
        obstacles_inflation=obstacles_inflation,
        sigma=sigma,
        cc=cc,
        cg=cg,
        ct=ct,
        dt_control=dt_control,
        corridor=corridor,
    )


def tracked_cost(
    pos: Array,
    U: Array,
    path_s: Array,
    path_dist_sq: Array,
    u_prev: Array,
    gates: Array,
    target_gates: Array,
    obstacles_pos: Array,
    obstacles_inflation: Array,
    sigma: Array,
    cc: CostConfig,
    cg: CostGeometry,
    ct: CheckTimes,
    dt_control: float,
    corridor: "Corridor | None" = None,
) -> Array:
    """Cost of a rollout whose positions at the check times and progress are already known.

    The part of `trajectory_cost` after the interpolation and the path tracking, which the
    feedback rollouts (`mppi/feedback.py`) do themselves.

    Args:
        pos: The initial position and the positions at the check times with shape (S + 1, 3).
        U: Applied action sequence with shape (H, 4), for the smoothness cost.
        path_s: Progress (S,) in meters at the check times, see `_track_path`.
        path_dist_sq: Squared distance (S,) to the path at the check times.
        u_prev: Last applied action with shape (4,).
        gates: Position and normal vector of every gate with shape (n_gates, 6), or (n_gates, 7)
            with the margin of every gate's frame, see `gate_frame_cost`.
        target_gates: The next gates of the race with shape (n, 7), see `gate_miss_cost`.
        obstacles_pos: Observed obstacle positions with shape (n_obstacles, 3).
        obstacles_inflation: Largest offset in meters of every obstacle with shape (n_obstacles,).
        sigma: Per-channel standard deviation of the sampling noise with shape (4,).
        cc: Weights and tunable constants of the cost.
        cg: Sizes of the drone, the gates and the obstacles.
        ct: Times at which the rollout is checked.
        dt_control: Control period in seconds.
        corridor: The tunnel around the path window, None without the corridor cost.

    Returns:
        The scalar cost.
    """
    w = discount_weights(ct.t, cc.discount_tau) * ct.dt / dt_control
    w = jnp.concatenate((jnp.ones(1), w))

    # Cost for control smoothness
    U_including_prev = jnp.vstack(
        (u_prev, U)
    )  # Include previous control input for smoothness calculation
    control_diff = jnp.diff(
        U_including_prev, axis=0
    )  # Compute differences between consecutive control inputs
    control_diff /= cc.smoothness_tolerance * jnp.maximum(1e-6, sigma)
    smoothness_cost = jnp.sum(jnp.linalg.norm(control_diff, axis=1))

    progress = progress_cost(path_s, discount_weights(ct.t, cc.progress_tau))
    contouring = contouring_cost(path_dist_sq, cc, w)
    gate_cost = gate_frame_cost(pos, gates, cg, w)
    miss_cost = gate_miss_cost(pos, target_gates, discount_weights(ct.t, cc.miss_tau), cc, cg)
    obstacles_cost = obstacle_cost(pos, obstacles_pos, obstacles_inflation, cc, cg, w)

    total = (
        cc.progress_weight * progress
        + cc.contouring_weight * contouring
        + cc.smoothness_weight * smoothness_cost
        + cc.gate_weight * gate_cost
        + cc.gate_miss_weight * miss_cost
        + cc.obstacle_weight * obstacles_cost
    )
    if corridor is None:
        return total
    return total + cc.tunnel_weight * corridor_cost(pos[1:], path_s, corridor, cc, w[1:])


def progress_cost(path_s: Array, w: Array) -> Array:
    """Negative progress along the reference path, in meters.

    Progress made later weighs less. Without a discount (all weights 1) it is the progress at the
    end of the rollout.

    As the softmin weights only depend on cost differences, rewarding progress is the same as
    penalizing the lack of it: hovering or flying backwards costs more than every rollout that
    advances.

    Args:
        path_s: Progress (S,) in meters of the rollout at the check times.
        w: Weight (S,) of the progress made up to every check since the previous one.

    Returns:
        The scalar cost, the negative progress.
    """
    return -jnp.sum(w * jnp.diff(path_s, prepend=0.0))


def contouring_cost(path_dist_sq: Array, cc: CostConfig, w: Array) -> Array:
    """Cost of the distance to the reference path, independent of time.

    Unlike the deviation from the time-indexed reference, it does not care where along the path
    a state is, so it does not pull a rollout towards a reference that runs ahead or behind.

    Args:
        path_dist_sq: Squared distance (S,) of the rollout's positions after the first to the
            path.
        cc: Weights and tunable constants of the cost.
        w: Weight of every state's running costs with shape (S + 1,).

    Returns:
        The scalar cost.
    """
    tol = jnp.maximum(1e-6, cc.contouring_tolerance)
    return jnp.sum(w[1:] * path_dist_sq / tol**2)


def gate_frame_cost(pos: Array, gates: Array, cg: CostGeometry, w: Array) -> Array:
    """Cost of the states inside a gate's frame, for every gate.

    The frame is a square ring around the opening, inflated by the drone's radius plus the gate's
    margin, if `gates` has one (e.g. for a gate whose true pose is not revealed yet). States in the
    opening or beside the frame are free. Inside the inflated frame, the cost rises from 1 at its
    edges with the depth into it, in multiples of the inflation.

    Args:
        pos: Positions of the rollout with shape (S + 1, 3).
        gates: Position and normal vector of every gate with shape (n_gates, 6), or (n_gates, 7)
            with the margin of every gate's frame, see `gate_frame_cost`.
        cg: Sizes of the drone and the gates.
        w: Weight of every state's running costs with shape (S + 1,).

    Returns:
        The scalar cost.
    """
    r = cg.drone_radius + (gates[None, :, 6] if gates.shape[-1] > 6 else 0.0)
    inner, outer = cg.gate.inner - r, cg.gate.outer + r
    along_normal, in_plane = _gate_frame_coordinates(
        pos[:, None, :] - gates[None, :, :3], gates[None, :, 3:6]
    )  # (S + 1, n_gates)
    in_frame = (
        (jnp.abs(along_normal) < cg.gate.half_depth + r) & (in_plane > inner) & (in_plane < outer)
    )
    depth = jnp.minimum(in_plane - inner, outer - in_plane) / r
    return jnp.sum(w[:, None] * jnp.where(in_frame, (1 + depth) ** 2, 0.0))


def gate_miss_cost(
    pos: Array, target_gates: Array, w: Array, cc: CostConfig, cg: CostGeometry
) -> Array:
    """Cost of missing one of the next gates: crossing its plane outside the opening.

    The next gates of the race are checked in order, each in the direction it has to be passed.
    A crossing outside the safe opening (the opening minus the drone's radius), but close enough to
    the gate's center to belong to it, is a miss, which includes flying past the gate. A later gate
    is only checked after the gate before it was passed, as the path may cross its plane earlier.
    Rollouts that do not reach the plane are not judged here, how fast to get there is left to the
    other costs.

    A miss decides the race wherever in the horizon it happens, so it is discounted separately from
    the running costs, with a longer time constant or not at all.

    Args:
        pos: Positions of the rollout with shape (S + 1, 3).
        target_gates: Position, normal in the passing direction and a validity flag (1 if there is
            such a gate, else 0) of the next gates, shape (n, 7).
        w: Weight (S,) of a miss at every check time.
        cc: Weights and tunable constants of the cost.
        cg: Sizes of the drone and the gates.

    Returns:
        The scalar cost: the weights of all misses summed, at most one per gate.
    """
    opening = cg.gate.inner - cg.drone_radius
    cost = 0.0
    started = jnp.ones(len(pos) - 1, dtype=bool)  # steps after the previous gate's pass
    for gate in target_gates:
        center, normal, valid = gate[:3], gate[3:6], gate[6]
        # steps (S,) that cross the plane forwards, and where between the two positions they do
        x = (pos - center) @ normal
        forward = (x[:-1] < 0) & (x[1:] >= 0)
        t = x[:-1] / jnp.where(forward, x[:-1] - x[1:], 1.0)
        crossing_pos = pos[:-1] + t[:, None] * (pos[1:] - pos[:-1])
        _, in_plane = _gate_frame_coordinates(crossing_pos - center, normal)

        miss = started & forward & (in_plane > opening) & (in_plane < cc.gate_miss_radius)
        cost += valid * jnp.max(w * miss)
        passed = started & forward & (in_plane <= opening)
        started = jnp.cumsum(passed) > 0
    return cost


def obstacle_cost(
    pos: Array,
    obstacles_pos: Array,
    obstacles_inflation: Array,
    cc: CostConfig,
    cg: CostGeometry,
    w: Array,
) -> Array:
    """Cost of coming close to an obstacle, for every obstacle.

    Obstacles are vertical poles, so the distance is checked in the x-y plane. An unrevealed pole
    can be anywhere within a disk around its observed nominal position, of which a tunable fraction
    is covered: the clearance is measured from the edge of that disk. Around it is a penalty tube
    with the radius at which drone and pole touch, plus a tunable margin. The cost of a state is 0
    outside the tube and rises quadratically to 1 at the disk's edge, and further inside it.

    Args:
        pos: Positions of the rollout with shape (S + 1, 3).
        obstacles_pos: Observed obstacle positions with shape (n_obstacles, 3).
        obstacles_inflation: Largest offset in meters of every obstacle from its observed position
            with shape (n_obstacles,), 0 once its true position is revealed.
        cc: Weights and tunable constants of the cost.
        cg: Sizes of the drone and the obstacles.
        w: Weight of every state's running costs with shape (S + 1,).

    Returns:
        The scalar cost.
    """
    obstacle_xy_distance = jnp.linalg.norm(pos[:, None, :2] - obstacles_pos[None, :, :2], axis=-1)
    clearance = obstacle_xy_distance - cc.obstacle_inflation * obstacles_inflation[None, :]
    # 0 outside the tube radius, rising to 1 at the disk's edge (and beyond, inside it)
    tube_penetration = jnp.maximum(1 - clearance / (cg.obstacle_contact + cc.obstacle_margin), 0)
    return jnp.sum(w[:, None] * tube_penetration**2)


class Corridor(NamedTuple):
    """Square tunnel around the path window, see `corridor_cost`."""

    geom: "PathGeometry"  # the path window
    half_width: Array  # (P,) half-width in meters at every point of the window


def corridor(geom: "PathGeometry", gate_distance: Array, w_gate: float, cc: CostConfig) -> Corridor:
    """The tunnel around the path window, narrowing to `w_gate` at the gates.

    The half-width goes from w_gate at a gate to `cc.tunnel_width` away from gates along a sigmoid
    of the distance d along the path to the nearest gate:

        W = w_gate + (tunnel_width - w_gate) * sigmoid((d - tunnel_d_mid) / tunnel_steepness)

    Args:
        geom: The prepared path window.
        gate_distance: Distance in meters along the path from every window point to the nearest
            gate with shape (P,).
        w_gate: Half-width in meters at a gate.
        cc: Weights and tunable constants of the cost.

    Returns:
        The tunnel.
    """
    sigmoid = jax.nn.sigmoid((gate_distance - cc.tunnel_d_mid) / cc.tunnel_steepness)
    return Corridor(geom, w_gate + (cc.tunnel_width - w_gate) * sigmoid)


def tunnel_frame(tangent: Array) -> tuple[Array, Array]:
    """Gravity-aligned axes of the tunnel's cross-section.

    Unlike the Frenet-Serret frame, this is defined on straight parts of the path, where the path
    passes the gates, and its axes coincide with those of an upright gate's opening. It is not
    defined for a vertical tangent.

    Args:
        tangent: Unit tangents of the path with shape (..., 3).

    Returns:
        - The horizontal axis n = normalize(z x t) with shape (..., 3).
        - The upward axis b = t x n with shape (..., 3).
    """
    n = jnp.cross(WORLD_UP, tangent)
    n = n / jnp.maximum(jnp.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
    return n, jnp.cross(tangent, n)


def tunnel_barrier(e_n: Array, e_b: Array, half_width: Array, alpha: float) -> Array:
    """Soft barrier on the four walls of the tunnel (MPCC++, Eq. 7 and 14).

    Each wall is a halfspace constraint h >= 0, penalised by log(1 + exp(-alpha * h)): about 0 well
    inside, log(2) on the wall and growing linearly with slope alpha outside.

    Args:
        e_n: Offset from the path along the horizontal axis n in meters with shape (...,).
        e_b: Offset from the path along the upward axis b in meters with shape (...,).
        half_width: Half-width of the tunnel in meters with shape (...,).
        alpha: Slope of the barrier in 1/m.

    Returns:
        The barrier values summed over the four walls with shape (...,).
    """
    walls = jnp.stack((half_width - e_n, half_width + e_n, half_width - e_b, half_width + e_b))
    return jnp.sum(jax.nn.softplus(-alpha * walls), axis=0)


def corridor_cost(pos: Array, path_s: Array, tunnel: Corridor, cc: CostConfig, w: Array) -> Array:
    """Cost of leaving the tunnel around the path.

    Every position is compared with the window point at its progress (the first point at or ahead
    of it): its offset from that point, without the component along the path, is split into the
    tunnel's horizontal and upward axes and penalised by `tunnel_barrier`.

    Args:
        pos: Positions at the check times with shape (S, 3).
        path_s: Progress in meters at the check times with shape (S,), relative to the drone's.
        tunnel: The tunnel around the path window.
        cc: Weights and tunable constants of the cost.
        w: Weight of every check with shape (S,).

    Returns:
        The scalar cost.
    """
    geom = tunnel.geom
    i = jnp.clip(jnp.searchsorted(geom.offsets, path_s), 0, len(geom.offsets) - 1)
    tangent = geom.tangents[i]
    d = pos - geom.points[i]
    lateral = d - jnp.sum(d * tangent, axis=-1, keepdims=True) * tangent
    n, b = tunnel_frame(tangent)
    e_n = jnp.sum(lateral * n, axis=-1)
    e_b = jnp.sum(lateral * b, axis=-1)
    return jnp.sum(w * tunnel_barrier(e_n, e_b, tunnel.half_width[i], cc.tunnel_alpha))


def discount_weights(t: Array, tau: float) -> Array:
    """Weight exp(-t / tau) of a cost at the times t. tau = 0 disables the discount (all 1)."""
    return jnp.exp(-t / tau) if tau > 0 else jnp.ones_like(t)


def _gate_frame_coordinates(offset: Array, normal: Array) -> tuple[Array, Array]:
    """Split offsets from a gate's center into the distance to its plane and the in-plane offset.

    Args:
        offset: Offsets from the gate's center with shape (..., 3).
        normal: The gate's unit normal with shape (..., 3), broadcastable to offset.

    Returns:
        The signed distance to the plane along the normal, and the in-plane offset in the
        max-norm of the gate's horizontal and vertical axis (the frame is square), both (...).
    """
    horizontal_axis = jnp.cross(normal, jnp.array([0.0, 0.0, 1.0]))
    horizontal_axis /= jnp.maximum(jnp.linalg.norm(horizontal_axis, axis=-1, keepdims=True), 1e-9)
    along_normal = jnp.sum(offset * normal, axis=-1)
    in_plane = jnp.maximum(
        jnp.abs(jnp.sum(offset * horizontal_axis, axis=-1)), jnp.abs(offset[..., 2])
    )
    return along_normal, in_plane


class PathGeometry(NamedTuple):
    """The path window prepared for following a rollout along it, see `track_path_step`."""

    points: Array  # (P, 3) positions
    offsets: Array  # (P,) progress relative to the drone's, in meters
    tangents: Array  # (P, 3) unit tangents
    distinct: Array  # (P,) False for the repeated points where the window is clipped at the start
    start: Array  # index of the drone's progress, where every rollout starts


def path_geometry(path_window: Array) -> PathGeometry:
    """Prepare the path window (P, 4) for `track_path_step`."""
    points, offsets = path_window[:, :3], path_window[:, 3]
    tangents = jnp.diff(points, axis=0, append=2 * points[-1:] - points[-2:-1])
    tangents /= jnp.maximum(jnp.linalg.norm(tangents, axis=-1, keepdims=True), 1e-9)

    # the window is clipped at the path's start, which repeats its first point
    distinct = jnp.append(jnp.diff(offsets) > 1e-6, True)
    start = jnp.argmin(jnp.abs(offsets) + jnp.where(distinct, 0.0, jnp.inf))
    return PathGeometry(points, offsets, tangents, distinct, start)


def track_path_step(
    geom: PathGeometry,
    i_prev: Array,
    p: Array,
    max_step: Array,
    progress_behind: float,
    n_behind: int,
    n_ahead: int,
) -> tuple[Array, Array, Array]:
    """Advance the progress of a rollout by one state, see `_track_path`.

    Args:
        geom: The prepared path window.
        i_prev: Window index of the previous state's progress.
        p: Position of the state with shape (3,).
        max_step: Largest progress in meters since the previous state.
        progress_behind: Largest step back in meters.
        n_behind: Number of window points a step back can reach.
        n_ahead: Number of window points a step ahead can reach.

    Returns:
        The state's window index, its progress in meters and its squared distance to the path.
    """
    points, offsets, tangents = geom.points, geom.offsets, geom.tangents
    local = jnp.arange(-n_behind, n_ahead + 1)
    # only the few points around the previous one can be reached, the rest is not looked at
    idx = jnp.clip(i_prev + local, 0, len(points) - 1)
    s_prev, s = offsets[i_prev], offsets[idx]
    reachable = (
        (s >= s_prev - progress_behind) & (s <= s_prev + max_step + 1e-4) & geom.distinct[idx]
    )
    reachable |= idx == i_prev
    dist_sq = jnp.sum(jnp.square(points[idx] - p), axis=-1)
    nearest = idx[jnp.argmin(jnp.where(reachable, dist_sq, jnp.inf))]
    d = p - points[nearest]
    lateral = d - jnp.dot(d, tangents[nearest]) * tangents[nearest]
    return nearest, offsets[nearest], jnp.sum(jnp.square(lateral))


def _track_path(
    pos: Array,
    path_window: Array,
    progress_behind: float,
    max_steps: Array,
    n_behind: int,
    n_ahead: int,
) -> tuple[Array, Array]:
    """Follow a rollout along the reference path: its progress and distance to the path per state.

    The progress is tracked state by state, starting at the drone's progress (0) at the first
    state: every state is projected onto the nearest window point within a short step behind and
    ahead of the previous state's progress. Projecting onto the whole
    window instead would let a rollout claim a later part of the path that passes close by, e.g.
    behind a gate it never flew through.

    The distance to the path is the offset from that window point without its component along
    the path's tangent there, so the spacing of the window's points does not add to it.

    Args:
        pos: Positions of the rollout with shape (S + 1, 3).
        path_window: Points of the reference path with shape (P, 4): positions and their
            progress relative to the drone's current progress, in meters.
        progress_behind: Largest step back in meters of the progress from one state to the next.
        max_steps: Largest progress in meters from one position to the next with shape (S,).
        n_behind: Number of window points a step back can reach.
        n_ahead: Number of window points a step ahead can reach.

    Returns:
        Progress (S,) in meters relative to the drone's progress and squared distance (S,) to the
        path, of the positions after the first.
    """
    geom = path_geometry(path_window)

    def step(i_prev: Array, inputs: tuple[Array, Array]) -> tuple[Array, tuple[Array, Array]]:
        p, max_step = inputs
        nearest, s, dist_sq = track_path_step(
            geom, i_prev, p, max_step, progress_behind, n_behind, n_ahead
        )
        return nearest, (s, dist_sq)

    _, (s, dist_sq) = jax.lax.scan(step, geom.start, (pos[1:], max_steps))
    return s, dist_sq
