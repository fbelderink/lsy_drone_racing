"""High level planner: the minimum-time path of a point mass through the gates (PMM).

The PMM planner fixes positions at its waypoints, but velocities only at the start and the end of a
trajectory. So the path is chained from one PMM trajectory per gate, each ending at the gate's
center with the velocity along the gate's normal: every gate is crossed straight. The crossing
speeds come from a first, unconstrained PMM trajectory through the gate centers. Where the next
gate lies behind the gate just passed, a turnaround waypoint beside or above its frame leads around
it. The PMM planner knows neither frames nor obstacles, so where a segment still collides, the
deepest point of each colliding stretch is pushed out, inserted as an extra waypoint and the
segment is planned again.

Only the path's geometry is used: it is converted into the knots of a `ProgressReference`, with the
unit tangent and the curvature vector from the trajectory's velocity and acceleration. The
trajectory itself, with its timing, is kept in `trajectory`.

The path always starts at the drone's start state and runs through the whole gate sequence, like
the spline planner's. Whenever an observed gate or obstacle pose changes, i.e. a revealed true pose
differs from the nominal one, it is planned again from there.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import numpy.linalg as la
from crazyflow.dynamics import Dynamics, load_params

from lsy_drone_racing.control.planner.pmm import PMMSettings, SampledTrajectory, plan_pmm
from lsy_drone_racing.control.planner.reference import ProgressReference
from lsy_drone_racing.control.planner.strategies import (
    deepest_points,
    gate_collisions,
    obstacle_collisions,
)
from lsy_drone_racing.control.utils.utils import (
    drone_collision_radius,
    gate_geometry,
    gate_poses_in_sequence,
    obstacle_radius,
)

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from lsy_drone_racing.control.utils.types import ObservationDict


class PMMPlanner:
    """Minimum-time point-mass path, crossing every gate straight, pushed out of collisions."""

    def __init__(
        self,
        obs: ObservationDict,
        config: dict,
        min_cross_speed: float = 1.0,
        turn_behind: float = 0.1,
        turn_exit: float = 0.5,
        turn_clearance: float = 0.15,
        overshoot: float = 0.5,
        end_speed: float = 3.0,
        max_vel: float = 11.0,
        acc_factor: float = 1.0,
        collision_margin: float = 0.01,
        push_margin: float = 0.01,
        max_repairs: int = 8,
        max_pushes: int = 8,
        sample_dt: float = 0.002,
        check_ds: float = 0.02,
        knot_spacing: float = 0.05,
        settings: PMMSettings = PMMSettings(),
    ):
        """Initialize the planner.

        Args:
            obs: The initial observation, whose position and velocity start the path.
            config: The race configuration.
            min_cross_speed: Lowest speed in m/s at which a gate is crossed.
            turn_behind: Distance in meters behind a gate's plane from which the next gate counts as
                behind it, so that a turnaround waypoint is added. Smaller distances are passed
                without, e.g. from one of two stacked gates to the other.
            turn_exit: Distance in meters of a turnaround waypoint behind the gate's plane.
            turn_clearance: Distance in meters between the frame's outer edge and the drone at a
                turnaround waypoint.
            overshoot: Distance in meters of the path's end behind the last gate.
            end_speed: Speed in m/s at the path's end, along the last gate's normal.
            max_vel: Speed limit of the planned trajectory in m/s.
            acc_factor: Fraction of the drone's maximum thrust acceleration the planner may use.
            collision_margin: Clearance in meters beyond the drone's radius below which the path
                collides with a frame or a pole.
            push_margin: Distance in meters by which a colliding point is pushed beyond the
                clearance.
            max_repairs: Maximum number of times a segment is repaired and planned again.
            max_pushes: Maximum number of waypoints inserted per repair.
            sample_dt: Sampling period in seconds of the planned trajectory.
            check_ds: Spacing in meters of the path points checked for collisions.
            knot_spacing: Distance in meters between the knots of the reference.
            settings: Settings of the PMM velocity optimization.
        """
        params = load_params(Dynamics.so_rpy_rotor_drag, config.sim.drone)
        self._gravity = float(-params["gravity_vec"][-1])
        self._max_acc = acc_factor * float(4 * params["thrust_max"] / params["mass"])
        self._max_vel = max_vel
        self._settings = settings

        drone_radius = drone_collision_radius(config.sim.drone)
        self._gate = gate_geometry()
        self._obstacle_radius = obstacle_radius()
        self._clearance = drone_radius + collision_margin
        self._push_margin = push_margin
        self._turn_side = self._gate.outer + drone_radius + turn_clearance

        self._min_cross_speed = min_cross_speed
        self._turn_behind = turn_behind
        self._turn_exit = turn_exit
        self._overshoot = overshoot
        self._end_speed = end_speed
        self._max_repairs = max_repairs
        self._max_pushes = max_pushes
        self._sample_dt = sample_dt
        self._check_ds = check_ds
        self._knot_spacing = knot_spacing

        self._start_pos = np.array(obs["pos"], dtype=np.float64)
        self._start_vel = np.array(obs["vel"], dtype=np.float64)
        self._poses: tuple[NDArray, ...] | None = None  # observed poses the path was planned for
        self._reference: ProgressReference | None = None
        self.trajectory: SampledTrajectory | None = None  # the last plan, with its timing
        self.n_repairs = 0  # Repairs of the last plan, for debugging

    def plan(self, obs: ObservationDict) -> tuple[ProgressReference, bool]:
        """Return the path, planned again if an observed gate or obstacle pose changed.

        Revealing a pose that equals the nominal one does not change the path, so it is not planned
        again: planning takes tens of milliseconds.

        Args:
            obs: The current observation.

        Returns:
            The path and whether it changed.
        """
        poses = tuple(np.array(obs[k]) for k in ("gates_pos", "gates_quat", "obstacles_pos"))
        unchanged = self._poses is not None and all(
            np.allclose(new, old, atol=1e-6) for new, old in zip(poses, self._poses)
        )
        if self._reference is not None and unchanged:
            return self._reference, False
        self._poses = poses
        self._reference = self._plan(obs)
        return self._reference, True

    def _plan(self, obs: ObservationDict) -> ProgressReference:
        """Chain one segment per gate, and one from the last gate to the path's end."""
        centers, normals = gate_poses_in_sequence(obs)
        end = centers[-1] + self._overshoot * normals[-1]
        end_vel = self._end_speed * normals[-1]
        # Crossing speeds from a trajectory through the centers without direction constraints
        free = plan_pmm(
            np.vstack([self._start_pos, centers, end]),
            self._start_vel,
            end_vel,
            self._max_acc,
            self._max_vel,
            gravity=self._gravity,
            settings=self._settings,
        )
        speeds = la.norm(free.waypoint_velocities()[1:-1], axis=1)
        crossings = normals * np.maximum(speeds, self._min_cross_speed)[:, None]

        targets = [*zip(centers, crossings), (end, end_vel)]
        pos, vel, t0 = self._start_pos, self._start_vel, 0.0
        pieces, self.n_repairs = [], 0
        for k, (target, target_vel) in enumerate(targets):
            waypoints = [pos]
            # The next gate lies behind the gate just passed: lead around its frame
            if k > 0 and np.dot(target - centers[k - 1], normals[k - 1]) < -self._turn_behind:
                waypoints.append(self._turnaround(centers[k - 1], normals[k - 1], target))
            samples, duration = self._segment(obs, np.array([*waypoints, target]), vel, target_vel)
            pieces.append(samples._replace(t=samples.t + t0))
            pos, vel, t0 = target, target_vel, t0 + duration

        # Every segment after the first starts with the previous one's end state: drop it once
        self.trajectory = SampledTrajectory(
            *(
                np.concatenate([field if i == 0 else field[1:] for i, field in enumerate(fields)])
                for fields in zip(*pieces)
            )
        )
        return reference_from_samples(self.trajectory, self._knot_spacing)

    def _segment(
        self, obs: ObservationDict, waypoints: NDArray, start_vel: NDArray, end_vel: NDArray
    ) -> tuple[SampledTrajectory, float]:
        """Plan one segment through its waypoints, repaired where it collides.

        Returns:
            The sampled segment, starting at time 0, and its duration in seconds.
        """
        for repair in range(self._max_repairs + 1):
            trajectory = plan_pmm(
                waypoints,
                start_vel,
                end_vel,
                self._max_acc,
                self._max_vel,
                gravity=self._gravity,
                settings=self._settings,
            )
            samples = trajectory.sample(self._sample_dt)
            pushed, pushed_s, waypoints_s = self._collisions(obs, samples, waypoints)
            if len(pushed) == 0 or repair == self._max_repairs:
                break
            self.n_repairs += 1
            index = np.searchsorted(waypoints_s, pushed_s)
            waypoints = np.insert(waypoints, index, pushed, axis=0)
        return samples, trajectory.duration

    def _turnaround(self, center: NDArray, normal: NDArray, target: NDArray) -> NDArray:
        """Waypoint behind a gate, beside or above its frame, towards the target.

        Never below the frame, where the gate's stand is.
        """
        horizontal = np.cross(normal, [0.0, 0.0, 1.0])
        horizontal /= max(la.norm(horizontal), 1e-9)
        sides = np.array([[0.0, 0.0, 1.0], horizontal, -horizontal])
        side = sides[np.argmax(sides @ (target - center))]
        return center + self._turn_exit * normal + self._turn_side * side

    def _collisions(
        self, obs: ObservationDict, samples: SampledTrajectory, waypoints: NDArray
    ) -> tuple[NDArray, NDArray, NDArray]:
        """Points to push out of collisions, their progress, and the progress of the waypoints.

        The path is resampled evenly in progress and checked against all frames and poles at their
        observed poses. The deepest point of each colliding stretch is pushed out.

        Returns:
            - Pushed points with shape (P, 3), at most max_pushes.
            - Their progress along the path in meters with shape (P,).
            - The progress of every waypoint with shape (W,).
        """
        seg = la.norm(np.diff(samples.pos, axis=0), axis=1)
        s_samples = np.append(0.0, np.cumsum(seg))
        n = max(int(s_samples[-1] / self._check_ds) + 1, 2)
        s = np.linspace(0.0, s_samples[-1], n)
        pos = np.stack([np.interp(s, s_samples, samples.pos[:, i]) for i in range(3)], axis=1)
        tangent = np.gradient(pos, axis=0)
        tangent /= np.maximum(la.norm(tangent, axis=1, keepdims=True), 1e-9)

        # Inflated by half the spacing: then clear points guarantee a clear path in between
        clearance = self._clearance + (s[1] - s[0]) / 2
        hits = [
            obstacle_collisions(
                pos,
                tangent,
                obs["obstacles_pos"],
                self._obstacle_radius,
                clearance,
                self._push_margin,
            ),
            gate_collisions(
                pos, obs["gates_pos"], obs["gates_quat"], self._gate, clearance, self._push_margin
            ),
        ]
        push = np.concatenate([h.push for h in hits], axis=1)  # (N, K, 3)
        deepest = deepest_points(np.concatenate([h.depth for h in hits], axis=1))  # (N, K)
        idx = np.flatnonzero(deepest.any(axis=1))[: self._max_pushes]
        pushed = pos[idx] + np.sum(np.where(deepest[idx, :, None], push[idx], 0.0), axis=1)

        return pushed, s[idx], self._waypoints_progress(pos, s, waypoints)

    def _waypoints_progress(self, pos: NDArray, s: NDArray, waypoints: NDArray) -> NDArray:
        """Progress of every waypoint along the path, which passes through all of them in order.

        A waypoint is matched to the first approach after the previous waypoint's, not to the
        closest point: the path may pass a place several times, and a later pass may come closer.

        Args:
            pos: Path points with shape (N, 3), evenly spaced in progress.
            s: Their progress with shape (N,).
            waypoints: The waypoints with shape (W, 3).

        Returns:
            The progress of every waypoint with shape (W,).
        """
        tolerance = 2 * (s[1] - s[0])  # the path passes the waypoints between two points
        waypoints_s, start = [], 0
        for waypoint in waypoints:
            dist = la.norm(pos[start:] - waypoint, axis=1)
            near = np.flatnonzero(dist < tolerance)
            if near.size:  # the closest point of the first approach
                first = near[0]
                end = (
                    first
                    + (np.flatnonzero(dist[first:] >= tolerance)[:1].tolist() or [len(dist)])[0]
                )
                start += first + int(np.argmin(dist[first:end]))
            else:  # should not happen, the closest remaining point then
                start += int(np.argmin(dist))
            waypoints_s.append(s[start])
        return np.array(waypoints_s)


def reference_from_samples(samples: SampledTrajectory, knot_spacing: float) -> ProgressReference:
    """Reference through a sampled trajectory, with knots every knot_spacing meters along it.

    The knots' derivatives are taken with respect to the progress: the unit tangent from the
    velocity, and the curvature vector from the acceleration's part normal to it. Where the
    trajectory is too slow to give a direction (its start from rest), the tangent points to the
    next knot and the curvature is zero.

    Args:
        samples: The trajectory, densely sampled in time.
        knot_spacing: Distance in meters between the knots.

    Returns:
        The reference, all of its knots fixed.
    """
    pos, vel, acc = samples.pos, samples.vel, samples.acc
    s = np.append(0.0, np.cumsum(la.norm(np.diff(pos, axis=0), axis=1)))
    idx = np.unique(np.searchsorted(s, np.arange(0.0, s[-1], knot_spacing)))
    idx = np.unique(np.append(idx, len(s) - 1))
    p, v, a = pos[idx], vel[idx], acc[idx]
    keep = np.append(True, la.norm(np.diff(p, axis=0), axis=1) > 1e-6)  # knots must not coincide
    p, v, a = p[keep], v[keep], a[keep]

    speed = la.norm(v, axis=1, keepdims=True)
    slow = speed[:, 0] < 0.1
    chord = np.diff(p, axis=0, append=2 * p[-1:] - p[-2:-1])  # towards the next knot
    tangent = np.where(slow[:, None], chord, v)
    tangent /= np.maximum(la.norm(tangent, axis=1, keepdims=True), 1e-9)
    normal_acc = a - np.sum(a * tangent, axis=1, keepdims=True) * tangent
    curvature = np.where(slow[:, None], 0.0, normal_acc / np.maximum(speed, 1e-9) ** 2)

    labels = np.full(len(p), ProgressReference.START_END_LABEL)
    return ProgressReference(p, tangent, curvature, labels, tangent_scale=np.zeros(0), M=4)
