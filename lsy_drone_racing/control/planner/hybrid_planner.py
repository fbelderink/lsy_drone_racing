"""Experiment: spline planner while poses are revealed, then one switch to the PMM planner.

Kept for traceability of the comparison in `planner/pmm/README.md` (question 2), not used by a
controller. Until all gates and obstacles are revealed, it is the spline planner with its collision
repair. Then it switches once to PMM, planned from the drone's current position and velocity
through the remaining gates, each crossed along its normal. PMM gets either the spline's repaired
points ahead of the drone as extra waypoints, or only the gates and repairs collisions itself.

As an experiment it reaches into other classes' private state:

- It reads the spline reference's knots (`_p`, `_pt_labels`) to find the repaired points.
- The new path starts at the drone, so at the switch it resets the path tracker's progress to 0.
  `tracker` must be set to the `PathTracker` using this planner before the switch.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

import numpy as np
import numpy.linalg as la

from lsy_drone_racing.control.planner.high_level_planner import SplinePlanner
from lsy_drone_racing.control.planner.pmm import SampledTrajectory, plan_pmm
from lsy_drone_racing.control.planner.pmm_planner import PMMPlanner, reference_from_samples
from lsy_drone_racing.control.planner.reference import ProgressReference
from lsy_drone_racing.control.utils.utils import gate_poses_in_sequence

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from lsy_drone_racing.control.mid_level.path_tracker import PathTracker
    from lsy_drone_racing.control.utils.types import ObservationDict


class HybridPlanner(PMMPlanner):
    """Spline planner until all gates and obstacles are revealed, then PMM from the drone."""

    def __init__(
        self, obs: ObservationDict, config: dict, use_spline_points: bool = True, **kwargs: object
    ):
        """Initialize the planner.

        Args:
            obs: The initial observation.
            config: The race configuration.
            use_spline_points: Pass the spline's repaired points ahead of the drone to PMM as extra
                waypoints. Otherwise PMM gets only the gates and repairs collisions itself.
            **kwargs: Settings of `PMMPlanner`.
        """
        super().__init__(obs, config, **kwargs)
        self._spline = SplinePlanner(obs, config)
        self.use_spline_points = use_spline_points
        self.tracker: PathTracker | None = None  # must be set before the switch, see module
        self.switched_at: tuple[int, int, float] | None = None  # (call, gates passed, seconds)
        self.n_spline_points = 0  # repaired points of the spline ahead of the drone at the switch
        self._calls = 0

    def plan(self, obs: ObservationDict) -> tuple[ProgressReference, bool]:
        """Return the spline's path until all poses are revealed, then PMM's.

        Args:
            obs: The current observation.

        Returns:
            The path and whether it changed.
        """
        self._calls += 1
        if self._reference is not None:  # switched: PMM for the rest of the race
            return self._reference, False
        ref, changed = self._spline.plan(obs)
        if not (np.all(obs["gates_visited"]) and np.all(obs["obstacles_visited"])):
            return ref, changed
        start = time.perf_counter()
        self._reference = self._plan_from_spline(obs, ref)
        self.switched_at = (self._calls, int(obs["n_gates_passed"]), time.perf_counter() - start)
        self.tracker._progress = 0.0  # the new path starts at the drone
        return self._reference, True

    def _plan_from_spline(
        self, obs: ObservationDict, spline_ref: ProgressReference
    ) -> ProgressReference:
        """Plan PMM from the drone's state through the remaining gates, see the module."""
        centers, normals = gate_poses_in_sequence(obs)
        n_passed = int(obs["n_gates_passed"])
        spline_points = self._spline_points(spline_ref, n_passed, len(centers))
        self.n_spline_points = sum(len(v) for v in spline_points.values())

        end = centers[-1] + self._overshoot * normals[-1]
        end_vel = self._end_speed * normals[-1]
        pos = np.array(obs["pos"], dtype=np.float64)
        vel = np.array(obs["vel"], dtype=np.float64)
        # Crossing speeds from a trajectory through the remaining centers without direction
        # constraints
        free = plan_pmm(
            np.vstack([pos, centers[n_passed:], end]),
            vel,
            end_vel,
            self._max_acc,
            self._max_vel,
            gravity=self._gravity,
            settings=self._settings,
        )
        speeds = la.norm(free.waypoint_velocities()[1:-1], axis=1)
        crossings = normals[n_passed:] * np.maximum(speeds, self._min_cross_speed)[:, None]

        targets = [*zip(centers[n_passed:], crossings), (end, end_vel)]
        pieces, t0, self.n_repairs = [], 0.0, 0
        for j, (target, target_vel) in enumerate(targets):
            k = n_passed + j  # sequence entry of the target, len(centers) for the path's end
            waypoints = [pos]
            # Not for the first segment: the drone has already left the gate just passed
            behind = k > 0 and np.dot(target - centers[k - 1], normals[k - 1]) < -self._turn_behind
            if behind and k > n_passed:
                waypoints.append(self._turnaround(centers[k - 1], normals[k - 1], target))
            if self.use_spline_points:
                waypoints += spline_points.get(k, [])
            samples, duration = self._segment(obs, np.array([*waypoints, target]), vel, target_vel)
            pieces.append(samples._replace(t=samples.t + t0))
            pos, vel, t0 = target, target_vel, t0 + duration

        self.trajectory = SampledTrajectory(
            *(
                np.concatenate([field if i == 0 else field[1:] for i, field in enumerate(fields)])
                for fields in zip(*pieces)
            )
        )
        return reference_from_samples(self.trajectory, self._knot_spacing)

    def _spline_points(
        self, spline_ref: ProgressReference, n_passed: int, n_gates: int
    ) -> dict[int, list[NDArray]]:
        """The spline's repaired points ahead of the drone, by the sequence entry they precede.

        Returns:
            For every remaining sequence entry (n_gates for the path's end), the repaired points
            between it and the previous gate, in path order.
        """
        labels, knots = spline_ref._pt_labels, spline_ref._p
        # Sequence entry of the last gate knot at or before every knot, -1 before the first gate
        gate_idx = np.cumsum(labels == ProgressReference.GATES_LABEL) - 1
        points = {k: [] for k in range(n_passed, n_gates + 1)}
        for s, label, p, gate in zip(spline_ref.s_knots, labels, knots, gate_idx):
            if label == ProgressReference.UPDATEABLE_LABEL and s > self.tracker.progress + 0.05:
                if gate + 1 >= n_passed:  # the point lies before the next gate knot
                    points[min(gate + 1, n_gates)].append(p)
        return points
