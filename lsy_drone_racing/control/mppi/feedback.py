"""Feedback sampling: MPPI samples offsets around a tracking controller that runs in the rollouts.

With open-loop sampling, the far part of the horizon is the warm-started tail of the plan, which
the discounted cost hardly optimizes, so it drifts off the path. Here, every rollout input is

    u = clip(m * pi(x, ref) + D_k, lo, hi)

where pi is a cheap position controller (`tracking_action`) that follows the path window by pure
pursuit, D_k is the sampled offset of grid step k (piecewise constant), and m is 1 for feedback
samples and 0 for the open-loop hover sample. The rollouts follow the path by default and the
noise only explores deviations from it. pi runs at every sub-step of the rollout (at most
`grid.feedback_substep` apart), not once per grid step: on the coarse steps of up to half a second,
feedback once per step would be useless. The rollout also tracks the progress along the path that
the cost needs (`track_path_step`), so the cost does not repeat it.

The cost checks the rollout at most `grid.substep` apart. With sub-steps of the same length, the
states at the check times are the simulated ones. With longer sub-steps, which halve the
sequential work of the scan, the positions at the check times are interpolated between the
sub-steps as for open-loop sampling (`interpolate_positions`), and the progress and the distance to
the path linearly (`at_checks`).

The MPPI update averages the offsets that were really applied, `u - pi(x, ref)` at the start of
every grid step (`FeedbackRollout.offsets`). Without clipping that is `D_k`, so the update is
`delta + sum w_i eps_i`; with clipping, and for the hover sample, it is the offset that reproduces
the applied action.
"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from lsy_drone_racing.control.mppi.cost import (
    CheckTimes,
    PathGeometry,
    interpolate_positions,
    track_path_step,
)
from lsy_drone_racing.control.mppi.dynamics import dynamics_step

if TYPE_CHECKING:
    from lsy_drone_racing.control.mppi.config import FeedbackConfig
    from lsy_drone_racing.control.mppi.dynamics import Discretization


class FeedbackRollout(NamedTuple):
    """One rollout of `feedback_rollout`."""

    X: Array  # (S + 1, 13) initial state and states after every sub-step
    U: Array  # (H, 4) action applied at the start of every grid step
    offsets: Array  # (H, 4) offset from the tracking controller at the start of every grid step
    s: Array  # (S,) progress in meters along the path after every sub-step
    dist_sq: Array  # (S,) squared distance to the path after every sub-step


class SubSteps(NamedTuple):
    """The simulation steps of a rollout: every grid step divided evenly."""

    step: Array  # (S,) grid step every sub-step belongs to
    first: Array  # (S,) whether a sub-step is the first of its grid step
    dts: Array  # (S,) sub-step lengths in seconds
    disc: Discretization  # discretization of every sub-step


class CheckMap(NamedTuple):
    """Where the cost's check times lie among the sub-steps, see `check_map`."""

    sub: Array  # (S,) sub-step every check time lies in
    frac: Array  # (S,) where in the sub-step, in (0, 1]


def check_map(n_sub: tuple[int, ...], n_checks: tuple[int, ...]) -> CheckMap:
    """Place the check times (n_checks per grid step) among the sub-steps (n_sub per grid step).

    Both divide every grid step evenly, so the placement is the same for every grid.
    """
    sub, frac, offset = [], [], 0
    for n, c in zip(n_sub, n_checks):
        q = np.arange(1, c + 1) * n / c  # end of the check in sub-steps of this grid step
        i = np.ceil(q - 1e-6).astype(int) - 1
        sub.append(offset + i)
        frac.append(q - i)
        offset += n
    return CheckMap(
        sub=jnp.asarray(np.concatenate(sub)),
        frac=jnp.asarray(np.concatenate(frac), dtype=jnp.float32),
    )


def at_checks(
    r: FeedbackRollout, sub_dts: Array, cm: CheckMap, s0: Array, dist_sq0: Array
) -> tuple[Array, Array, Array]:
    """Positions, progress and squared distance to the path of a rollout at the check times.

    Args:
        r: The rollout, simulated at the sub-steps.
        sub_dts: Sub-step lengths with shape (S_sub,).
        cm: The check times among the sub-steps.
        s0: Progress at the initial state.
        dist_sq0: Squared distance to the path of the initial state.

    Returns:
        The initial position and the positions at the S check times (S + 1, 3), the progress (S,)
        and the squared distance to the path (S,) at the check times.
    """
    pos = interpolate_positions(r.X, sub_dts, CheckTimes(cm.sub, cm.frac, None, None))

    def lerp(values: Array, first: Array) -> Array:
        v = jnp.concatenate((first[None], values))
        return (1 - cm.frac) * v[cm.sub] + cm.frac * v[cm.sub + 1]

    return pos, lerp(r.s, s0), lerp(r.dist_sq, dist_sq0)


class TrackingPath(NamedTuple):
    """The path window with what the tracking controller needs at every point."""

    geom: PathGeometry
    speed: Array  # (P,) target speed in m/s


def target_speeds(geom: PathGeometry, fc: FeedbackConfig, v0: Array | None = None) -> Array:
    """Target speed at every point of the path window, limited in curves and before them.

    The speed is at most v_max and sqrt(a_lat_max / curvature), and a backward pass limits it so
    that the drone can brake at a_brake to the speed of every later point. With `fc.a_accel`, it
    is also at most sqrt(v0^2 + 2 a_accel d) at the distance d ahead of the drone's progress, a
    ramp from the drone's current speed v0.

    Args:
        geom: The prepared path window.
        fc: Parameters of the tracking controller.
        v0: The drone's current speed in m/s, needed with `fc.a_accel`.

    Returns:
        The target speeds with shape (P,).
    """
    ds = jnp.maximum(jnp.diff(geom.offsets, append=geom.offsets[-1:] + 1.0), 1e-3)
    # turn of the tangent from the previous point, 0 where the window repeats the path's start
    turn = jnp.linalg.norm(jnp.diff(geom.tangents, axis=0, prepend=geom.tangents[:1]), axis=-1)
    valid = geom.distinct & jnp.roll(geom.distinct, 1)
    curvature = jnp.where(valid, turn / jnp.roll(ds, 1), 0.0)
    v = jnp.minimum(fc.v_max, jnp.sqrt(fc.a_lat_max / jnp.maximum(curvature, 1e-6)))

    def brake(v_next: Array, inputs: tuple[Array, Array]) -> tuple[Array, Array]:
        v_here, d = inputs
        v_here = jnp.minimum(v_here, jnp.sqrt(v_next**2 + 2 * fc.a_brake * d))
        return v_here, v_here

    _, v = jax.lax.scan(brake, v[-1], (v, ds), reverse=True)
    if fc.a_accel > 0:
        ahead = jnp.maximum(geom.offsets - geom.offsets[geom.start], 0.0)
        v = jnp.minimum(v, jnp.sqrt(v0**2 + 2 * fc.a_accel * ahead))
    return v


def tracking_action(
    x: Array,
    p_ref: Array,
    v_ref: Array,
    tangent: Array,
    fc: FeedbackConfig,
    params: dict,
    dist_acc: Array,
) -> Array:
    """PD position controller with gravity compensation and a tilt limit, as an action.

    The position error is only taken across the path (without its component along `tangent`):
    along the path, the speed is set by the velocity reference alone, so a reference point ahead of
    the drone does not push it faster than the target speed.

    Args:
        x: State [pos, rpy, vel, drpy, thrust] with shape (13,).
        p_ref: Reference position with shape (3,).
        v_ref: Reference velocity with shape (3,).
        tangent: Unit tangent of the path at the reference with shape (3,).
        fc: Parameters of the tracking controller.
        params: Drone parameters of the prediction model.
        dist_acc: Disturbance acceleration of the model with shape (3,), compensated.

    Returns:
        The action [roll, pitch, yaw, thrust] with shape (4,), not clipped.
    """
    pos, rpy, vel = x[:3], x[3:6], x[6:9]
    e = p_ref - pos
    e = e - jnp.dot(e, tangent) * tangent
    acc = jnp.asarray(fc.kp) * e + jnp.asarray(fc.kd) * (v_ref - vel) - dist_acc
    g = -params["gravity_vec"][-1]
    acc_z = jnp.maximum(acc[2] + g, fc.min_thrust_acc)
    acc_xy = acc[:2]
    xy_max = acc_z * jnp.tan(fc.max_tilt)
    acc_xy = acc_xy * jnp.minimum(1.0, xy_max / jnp.maximum(jnp.linalg.norm(acc_xy), 1e-6))
    force = params["mass"] * jnp.concatenate((acc_xy, acc_z[None]))
    z_des = force / jnp.linalg.norm(force)
    # z axis of R = Rz(yaw) Ry(pitch) Rx(roll) ("xyz" extrinsic) for yaw = 0
    roll = jnp.arcsin(jnp.clip(-z_des[1], -1.0, 1.0))
    pitch = jnp.arctan2(z_des[0], z_des[2])
    # the thrust acts along the current body z axis, as in `attitude_controller.py`
    r, p, y = rpy[0], rpy[1], rpy[2]
    z_body = jnp.array(
        [
            jnp.cos(r) * jnp.sin(p) * jnp.cos(y) + jnp.sin(r) * jnp.sin(y),
            jnp.cos(r) * jnp.sin(p) * jnp.sin(y) - jnp.sin(r) * jnp.cos(y),
            jnp.cos(p) * jnp.cos(r),
        ]
    )
    thrust = jnp.maximum(jnp.dot(force, z_body), 0.0)
    thrust_cmd = (thrust - params["acc_coef"]) / params["cmd_f_coef"]
    # the attitude settles at -cmd_rpy_coef / rpy_coef times the command
    gain = -jnp.asarray(params["rpy_coef"][:2]) / jnp.asarray(params["cmd_rpy_coef"][:2])
    return jnp.concatenate((gain * jnp.stack((roll, pitch)), jnp.zeros(1), thrust_cmd[None]))


def pursuit_reference(
    path: TrackingPath, i: Array, n_lookahead: int, last: Array | None = None
) -> tuple[Array, Array, Array]:
    """Reference point, velocity and tangent `n_lookahead` window points ahead of index i.

    `last` is the window's last index in `path`, None for the end of `path`.
    """
    j = jnp.minimum(i + n_lookahead, len(path.speed) - 1 if last is None else last)
    tangent = path.geom.tangents[j]
    return path.geom.points[j], jnp.minimum(path.speed[i], path.speed[j]) * tangent, tangent


def feedback_rollout(
    x0: Array,
    sample: tuple[Array, Array],
    *,
    path: TrackingPath,
    sub: SubSteps,
    lo: Array,
    hi: Array,
    params: dict,
    fc: FeedbackConfig,
    dist_acc: Array,
    max_speed: float,
    progress_behind: float,
    path_reach: tuple[int, int],
    n_lookahead: int,
    unroll: int = 1,
    bounds: tuple[Array, Array] | None = None,
) -> FeedbackRollout:
    """Simulate one sample of offsets with the tracking controller in the loop.

    Args:
        x0: Initial state with shape (13,).
        sample: Offsets D with shape (H, 4) and the feedback flag m (scalar, 1 or 0).
        path: The path window with the target speeds.
        sub: The sub-steps the rollout is simulated at.
        lo: Lower input limits with shape (4,).
        hi: Upper input limits with shape (4,).
        params: Drone parameters of the prediction model.
        fc: Parameters of the tracking controller.
        dist_acc: Disturbance acceleration in the world frame with shape (3,).
        max_speed: Largest progress in m/s of a rollout, see `_track_path`.
        progress_behind: Largest step back in meters of the progress between two sub-steps.
        path_reach: Number of window points a sub-step can reach behind and ahead.
        n_lookahead: Number of window points between the progress and the pursuit reference.
        unroll: Sub-steps per iteration of the scan. On the GPU, an iteration costs more launch
            overhead than computation, so unrolling a few is faster. The result is the same up to
            float rounding (which is enough to change single flights).
        bounds: First and last index of the rollout's window in `path`, None for all of it.

    Returns:
        The rollout, see `FeedbackRollout`.
    """
    D, m = sample
    model = FeedbackModel(
        path=path,
        lo=lo,
        hi=hi,
        params=params,
        fc=fc,
        dist_acc=dist_acc,
        max_speed=max_speed,
        progress_behind=progress_behind,
        path_reach=path_reach,
        n_lookahead=n_lookahead,
        bounds=bounds,
    )

    def step_fn(carry: tuple[Array, Array], inputs: tuple) -> tuple[tuple, tuple]:
        x, i = carry
        k, dt, disc = inputs
        return feedback_substep(model, x, i, D[k], m, dt, disc)

    _, (X, U, offsets, s, dist_sq) = jax.lax.scan(
        step_fn, (x0, path.geom.start), (sub.step, sub.dts, sub.disc), unroll=unroll
    )
    first = jnp.nonzero(sub.first, size=D.shape[0])[0]
    return FeedbackRollout(
        X=jnp.vstack((x0, X)), U=U[first], offsets=offsets[first], s=s, dist_sq=dist_sq
    )


class FeedbackModel(NamedTuple):
    """What a sub-step of `feedback_rollout` needs besides the state, see its arguments."""

    path: TrackingPath
    lo: Array
    hi: Array
    params: dict
    fc: FeedbackConfig
    dist_acc: Array
    max_speed: float
    progress_behind: float
    path_reach: tuple[int, int]
    n_lookahead: int
    # First and last index of the rollout's window in `path`, None for all of it
    bounds: tuple[Array, Array] | None = None


def feedback_substep(
    model: FeedbackModel,
    x: Array,
    i: Array,
    offset: Array,
    m: Array,
    dt: Array,
    disc: Discretization,
) -> tuple[tuple[Array, Array], tuple]:
    """One sub-step of a feedback rollout: tracking action plus offset, dynamics, progress.

    Args:
        model: The rollout's fixed data.
        x: State with shape (13,).
        i: Path window index of the state's progress.
        offset: Offset of this grid step with shape (4,).
        m: Feedback flag (scalar, 1 or 0).
        dt: Sub-step length in seconds.
        disc: Discretization of the sub-step.

    Returns:
        The next state and window index, and the outputs: next state, applied action, applied
        offset, progress and squared distance to the path.
    """
    path = model.path
    last = None if model.bounds is None else model.bounds[1]
    p_ref, v_ref, tangent = pursuit_reference(path, i, model.n_lookahead, last)
    pi = tracking_action(x, p_ref, v_ref, tangent, model.fc, model.params, model.dist_acc)
    u = jnp.clip(m * pi + offset, model.lo, model.hi)
    x_next = dynamics_step(x, u, model.params, dt, disc, model.dist_acc)
    i_next, s, dist_sq = track_path_step(
        path.geom,
        i,
        x_next[:3],
        model.max_speed * dt,
        model.progress_behind,
        *model.path_reach,
        bounds=model.bounds,
    )
    return (x_next, i_next), (x_next, u, u - pi, s, dist_sq)


def joint_feedback_rollouts(
    x0s: list[Array],
    samples: list[tuple[Array, Array]],
    models: list[FeedbackModel],
    subs: list[SubSteps],
    unroll: int = 1,
    passive_speed: Array | None = None,
) -> list[FeedbackRollout]:
    """The feedback rollouts of two drones' samples as one batch.

    The time of the feedback rollouts comes from the scan's sequential sub-steps, not from the
    number of samples (JWS-31). Here the samples of both drones form one batch that runs through
    the same scan, with the same operations per sub-step as for one drone: what differs per drone
    is selected per sample. Their path windows are concatenated into one, which a sample only
    leaves within its own part (`FeedbackModel.bounds`); the sub-step lengths, the discretization
    and the disturbance are selected elementwise. Two separate batches in one scan would double
    the operations per sub-step instead, which costs as much as a second step on the GPU.

    Args:
        x0s: Initial state (13,) of every drone.
        samples: Offsets (N_a, H, 4) and feedback flags (N_a,) of every drone.
        models: Fixed data of every drone's rollouts. Their path windows have the same number of
            points, and everything but the path and the disturbance is the same.
        subs: Sub-steps of every drone's grid, with the same `step` and `first`.
        unroll: Sub-steps per iteration of the scan, see `feedback_rollout`.
        passive_speed: Target speeds (P,) along the second drone's path window. If given, one more
            rollout joins the batch: the second drone following its path with the tracking
            controller alone (no offsets) at these speeds.

    Returns:
        The batched rollouts of every drone, with a leading axis of N_a as `jax.vmap` of
        `feedback_rollout` returns them. With `passive_speed`, followed by that rollout, with a
        leading axis of 1.
    """
    if len(models) == 1:
        assert passive_speed is None, "the passive rollout is the second drone's"
        rollout = partial(feedback_rollout, sub=subs[0], unroll=unroll, **models[0]._asdict())
        return [jax.vmap(rollout, in_axes=(None, 0))(x0s[0], samples[0])]
    assert len(models) == 2, "the per-sample selection is written for two drones"
    m0, m1 = models
    n_points = len(m0.path.speed)
    paths = [m0.path, m1.path]
    counts = [len(m) for _, m in samples]
    drone = list(range(len(counts)))  # the drone of every group of samples
    if passive_speed is not None:
        # A third group: the second drone, on a copy of its window with the other speeds
        paths.append(m1.path._replace(speed=passive_speed))
        counts.append(1)
        drone.append(1)
        x0s = [*x0s, x0s[1]]
        H = samples[1][0].shape[1:]
        samples = [*samples, (jnp.zeros((1, *H), dtype=jnp.float32), jnp.ones(1))]
    path = jax.tree.map(lambda *a: jnp.concatenate(a) if a[0].ndim else a[0], *paths)
    # Per sample: whose dynamics and disturbance (agent), and which part of the window (segment)
    agent = jnp.concatenate([jnp.full(n, k, dtype=jnp.int32) for k, n in zip(drone, counts)])
    segment = jnp.concatenate([jnp.full(n, k, dtype=jnp.int32) for k, n in enumerate(counts)])
    x0 = jnp.concatenate([jnp.broadcast_to(x, (n, x.shape[0])) for x, n in zip(x0s, counts)])
    D = jnp.concatenate([d for d, _ in samples])
    m = jnp.concatenate([f for _, f in samples])

    def one(x0: Array, D: Array, m: Array, a: Array, g: Array) -> tuple:
        first = g * n_points
        model = m0._replace(
            path=path,
            dist_acc=jnp.where(a == 0, m0.dist_acc, m1.dist_acc),
            bounds=(first, first + n_points - 1),
        )
        start = first + jnp.where(a == 0, m0.path.geom.start, m1.path.geom.start)

        def step_fn(carry: tuple[Array, Array], inputs: tuple) -> tuple[tuple, tuple]:
            x, i = carry
            k, dts, discs = inputs
            dt = jnp.where(a == 0, dts[0], dts[1])
            disc = jax.tree.map(lambda u, v: jnp.where(a == 0, u, v), *discs)
            return feedback_substep(model, x, i, D[k], m, dt, disc)

        xs = (subs[0].step, (subs[0].dts, subs[1].dts), (subs[0].disc, subs[1].disc))
        _, out = jax.lax.scan(step_fn, (x0, start), xs, unroll=unroll)
        return out

    X, U, offsets, s, dist_sq = jax.vmap(one)(x0, D, m, agent, segment)
    first = jnp.nonzero(subs[0].first, size=D.shape[1])[0]
    rollouts, begin = [], 0
    for x, n in zip(x0s, counts):
        part = slice(begin, begin + n)
        begin += n
        X0 = jnp.broadcast_to(x, (n, 1, x.shape[0]))
        rollouts.append(
            FeedbackRollout(
                X=jnp.concatenate((X0, X[part]), axis=1),
                U=U[part][:, first],
                offsets=offsets[part][:, first],
                s=s[part],
                dist_sq=dist_sq[part],
            )
        )
    return rollouts


def first_action(
    x0: Array,
    offset: Array,
    *,
    path: TrackingPath,
    lo: Array,
    hi: Array,
    params: dict,
    fc: FeedbackConfig,
    dist_acc: Array,
    n_lookahead: int,
) -> Array:
    """The action of the first sub-step of `feedback_rollout` with the feedback flag 1.

    The action to apply now, without simulating the rest of the rollout.
    """
    p_ref, v_ref, tangent = pursuit_reference(path, path.geom.start, n_lookahead)
    pi = tracking_action(x0, p_ref, v_ref, tangent, fc, params, dist_acc)
    return jnp.clip(pi + offset, lo, hi)


def feedback_samples(
    key: Array,
    U_nom: Array,
    *,
    sigma: Array,
    n_samples: int,
    U_hover: Array,
    n_near: int,
    near_fraction: float,
) -> tuple[Array, Array]:
    """Gaussian offsets around the nominal offsets, with the feedback flag of every sample.

    The first samples are fixed: the nominal offsets (no noise), the tracking controller alone
    (zero offsets) and open-loop hovering (flag 0), the fallback for stopping.

    Args:
        key: JAX PRNG key.
        U_nom: Nominal offsets with shape (H, 4).
        sigma: Standard deviation per step and channel with shape (H, 4).
        n_samples: Number of samples N.
        U_hover: Hover action sequence with shape (H, 4).
        n_near: Number of leading steps that the near-only samples perturb.
        near_fraction: Fraction of the samples with noise on the first n_near steps only.

    Returns:
        The offsets (N, H, 4) and the feedback flags (N,).
    """
    noise = jax.random.normal(key, (n_samples, *U_nom.shape), dtype=jnp.float32)
    noise = noise.at[: int(near_fraction * n_samples), n_near:].set(0.0)
    D = U_nom + sigma * noise
    D = D.at[0].set(U_nom).at[1].set(0.0).at[2].set(U_hover)
    m = jnp.ones(n_samples, dtype=jnp.float32).at[2].set(0.0)
    return D, m
