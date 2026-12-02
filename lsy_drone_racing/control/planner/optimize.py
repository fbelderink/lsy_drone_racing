"""Choice of the side every obstacle is passed on, once all gates and obstacles are revealed.

The reference is split at the gates: a quintic Hermite piece only depends on the knots at its two
ends, so with the gate knots fixed, every segment between two consecutive gates can be changed
without touching the others, and the path stays curvature-continuous at the gates. A segment that is
flown in several laps is handled once.

For every segment, the obstacles its path passes close to define the choices. Every combination
of choices becomes a candidate: per obstacle a knot at the same passing distance on either side,
or no knot. The cheapest candidate that clears all frames and obstacles is chosen.
"""

from __future__ import annotations

import itertools
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import numpy.linalg as la

from lsy_drone_racing.control.planner.reference import ProgressReference
from lsy_drone_racing.control.planner.strategies import (
    CollisionAvoidanceStrategy,
    obstacle_collisions,
)

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from lsy_drone_racing.control.utils.types import ObservationDict


class Candidate(NamedTuple):
    """A candidate for one segment: the path from its start to its end gate and its cost."""

    segment: int  # Index into SplinePathOptimizer._segments_indices
    # Per nearby obstacle: +1 knot on its left, -1 on its right, 0 no knot
    sides: tuple[int, ...]
    ref: ProgressReference  # The segment alone, its first and last knot are the gates
    cost: float  # See SplinePathOptimizer.candidate_cost, inf if it collides


class SplinePathOptimizer:
    """Chooses, for every segment between two gates, the side each nearby obstacle is passed on."""

    def __init__(
        self,
        obs: ObservationDict,
        config: dict,
        near_dist: float = 0.5,
        pass_margin: float = 0.05,
        curvature_weight: float = 0.0,
    ):
        """Initialize the optimizer.

        Args:
            obs: An observation with the gate sequence.
            config: The race configuration.
            near_dist: Horizontal distance in meters from an obstacle's axis within which the
                segment's path counts as passing it, so that its side is chosen.
            pass_margin: Distance in meters beyond the collision clearance at which a candidate's
                knot passes an obstacle, on either side.
            curvature_weight: Weight of the integrated squared curvature in the cost, 0 for the
                length only.
        """
        self._segments_indices = self._compute_segments(obs)
        # Collision checks and their clearance are the path repair's
        self._collisions = CollisionAvoidanceStrategy(config)
        self._obstacle_radius = self._collisions._obstacle_radius
        self._pass_dist = self._obstacle_radius + self._collisions._clearance + pass_margin
        self._near_dist = near_dist
        self._curvature_weight = curvature_weight

    @staticmethod
    def _sequence_pairs(obs: ObservationDict) -> NDArray:
        """Consecutive passes of the gate sequence as (gate_i, dir_i, gate_j, dir_j), (n - 1, 4)."""
        seq = np.stack([obs["gate_sequence"], obs["gate_sequence_direction"]], axis=-1)  # (n, 2)
        return np.concatenate([seq[:-1], seq[1:]], axis=-1).astype(int)

    @staticmethod
    def _compute_segments(obs: ObservationDict) -> list[tuple[int, int, int, int]]:
        """A segment is defined by its start and end gate and the directions they are passed in.

        This is more general than needed for our tracks: there, a gate pair is always flown with
        the same passing directions, so the directions never split a pair into two segments and
        this is the same as keying by (gate_i, gate_j). On a track that flies one pair in different
        directions, the tangents at the segment's ends differ, so it becomes separate segments.

        Returns:
            The distinct segments in the order of their first occurrence in the sequence.
        """
        return list(dict.fromkeys(map(tuple, SplinePathOptimizer._sequence_pairs(obs).tolist())))

    def _first_occurrences(self, obs: ObservationDict) -> NDArray:
        """Index j in the gate sequence of every segment's first occurrence, (n_segments,).

        The segment then runs from the j-th to the (j + 1)-th gate knot of the reference.
        """
        pairs = self._sequence_pairs(obs)  # (n_pairs, 4)
        segments = np.asarray(self._segments_indices)  # (n_segments, 4)
        # argmax returns the first True
        return (segments[:, None, :] == pairs[None, :, :]).all(-1).argmax(-1)

    def _segment_progress(self, ref: ProgressReference, obs: ObservationDict, N: int) -> NDArray:
        """Progress between the two gates of each segment's first occurrence, (n_segments, N).

        Gate j of obs["gate_sequence"] is the j-th gate knot of ref.
        """
        gate_slots = ref.get_gate_slots_dense()
        j = self._first_occurrences(obs)
        s0 = ref.dense_s[gate_slots[j]]  # (n_segments,)
        s1 = ref.dense_s[gate_slots[j + 1]]  # (n_segments,)
        return np.linspace(s0, s1, N, axis=-1)

    def _extract_reference_segments(
        self, ref: ProgressReference, obs: ObservationDict, N: int = 64
    ) -> NDArray:
        """Reference positions between the two gates of each segment, resampled uniformly in s.

        A segment that is flown several times is taken from its first occurrence in the sequence.

        Args:
            ref: Reference to extract the segments from.
            obs: Observation holding the gate sequence the reference was built from.
            N: Number of samples per segment, including both gate positions.

        Returns:
            (n_segments, N, 3) positions, ordered like self._segments_indices.
        """
        return ref(self._segment_progress(ref, obs, N))

    def _segment_knots(
        self, ref: ProgressReference, obs: ObservationDict
    ) -> list[tuple[NDArray, NDArray, NDArray, NDArray]]:
        """Knots of every segment's first occurrence, from its start to its end gate knot.

        Returns:
            Per segment: positions, first and second derivatives (K, 3), and labels (K,).
        """
        gate_slots = ref._get_gate_slots()
        knots = []
        for j in self._first_occurrences(obs):
            k = slice(gate_slots[j], gate_slots[j + 1] + 1)
            knots.append((ref._p[k], ref._v[k], ref._a[k], ref._pt_labels[k]))
        return knots

    def _nearby_obstacles(
        self, pos: NDArray, tangent: NDArray, obstacles: NDArray
    ) -> tuple[NDArray, NDArray]:
        """Obstacles the path passes within near_dist of, and the path sample closest to each.

        Args:
            pos: (N, 3) positions along the segment.
            tangent: (N, 3) unit tangents along the segment.
            obstacles: (O, 3) obstacle positions, the tops of the poles.

        Returns:
            The indices of the nearby obstacles (k,) and of their closest path samples (k,).
        """
        # A collision check with near_dist as clearance: its hits are the nearby obstacles, and
        # the deepest sample is the closest one
        depth = obstacle_collisions(
            pos, tangent, obstacles, self._obstacle_radius, self._near_dist - self._obstacle_radius
        ).depth  # (N, O)
        near = np.flatnonzero(depth.max(axis=0) > -np.inf)
        return near, depth[:, near].argmax(axis=0)

    def candidates(
        self,
        segment: int,
        ref: ProgressReference,
        s: NDArray,
        knots: tuple[NDArray, NDArray, NDArray, NDArray],
        obs: ObservationDict,
    ) -> list[Candidate]:
        """All combinations of sides or no knot for the obstacles near a segment, with their costs.

        Every nearby obstacle either gets one knot at pass_dist from its axis on the chosen side,
        left or right of the path's direction where it is closest, or no knot. Without a knot the
        path is left to pass the obstacle wherever the other knots put it, which is shorter if it
        already clears it; the collision check rejects it otherwise. The knot's tangent follows
        the path, its second derivative is 0. The segment's extra knots from avoiding gate frames
        are kept, those from avoiding obstacles are replaced.

        Args:
            segment: Index of the segment.
            ref: The current reference.
            s: (N,) progress of the segment on ref, from its start to its end gate.
            knots: The segment's current knots, see `_segment_knots`.
            obs: The current observation, with all gates and obstacles revealed.

        Returns:
            One candidate per combination of choices, 3^k for k nearby obstacles.
        """
        pos, tangent = ref(s), ref(s, nu=1)
        obstacles = np.asarray(obs["obstacles_pos"])
        near, closest = self._nearby_obstacles(pos, tangent, obstacles)
        p, v, a, labels = knots

        # Kept gate-frame knots, placed along the path by their closest sample
        keep = np.flatnonzero(labels == ProgressReference.GATE_EXTRA_LABEL)
        keep_at = la.norm(pos[None, :, :] - p[keep, None, :], axis=-1).argmin(axis=1)
        new_labels = np.full(len(near), ProgressReference.OBSTACLE_EXTRA_LABEL)

        left = np.stack([-tangent[:, 1], tangent[:, 0], np.zeros(len(s))], axis=1)
        left /= np.maximum(la.norm(left, axis=1, keepdims=True), 1e-9)

        candidates = []
        for sides in itertools.product((1, -1, 0), repeat=len(near)):
            sides_arr = np.asarray(sides, dtype=int)
            put = sides_arr != 0  # obstacles that get a knot
            at = closest[put]
            new_p = obstacles[near[put]].copy()
            new_p[:, :2] += self._pass_dist * sides_arr[put, None] * left[at, :2]
            new_p[:, 2] = pos[at, 2]
            order = np.argsort(np.concatenate([keep_at, at]), kind="stable")
            inner_p = np.concatenate([p[keep], new_p])[order]
            inner_v = np.concatenate([v[keep], tangent[at]])[order]
            inner_a = np.concatenate([a[keep], np.zeros_like(new_p)])[order]
            inner_labels = np.concatenate([labels[keep], new_labels[put]])[order]
            cand = self._segment_reference(
                ref,
                np.vstack([p[:1], inner_p, p[-1:]]),
                np.vstack([v[:1], inner_v, v[-1:]]),
                np.vstack([a[:1], inner_a, a[-1:]]),
                np.concatenate([labels[:1], inner_labels, labels[-1:]]),
            )
            candidates.append(Candidate(segment, sides, cand, self.candidate_cost(cand, obs)))
        return candidates

    @staticmethod
    def _segment_reference(
        ref: ProgressReference, p: NDArray, v: NDArray, a: NDArray, labels: NDArray
    ) -> ProgressReference | None:
        """The segment through the given knots on its own, None if knots coincide.

        A piece of the spline only depends on its two knots, so this is exactly the segment's
        shape in the whole reference.
        """
        try:
            return ProgressReference(p, v, a, labels, ref._tangent_scale, M=ref._M)
        except ValueError:  # consecutive knots coincide
            return None

    def candidate_cost(self, cand: ProgressReference | None, obs: ObservationDict) -> float:
        """Cost of a candidate segment: its length, plus its weighted squared curvature.

        Args:
            cand: The candidate segment, see `_segment_reference`.
            obs: The current observation, with all gates and obstacles revealed.

        Returns:
            Length in meters plus curvature_weight times the integrated squared curvature, or inf
            if the segment collides with a frame or an obstacle, or its knots coincide.
        """
        if cand is None or self._collisions.collides(obs, cand):
            return np.inf
        s = cand.dense_s
        bending = np.trapezoid(np.sum(cand(s, nu=2) ** 2, axis=1), s)
        return float(cand.length + self._curvature_weight * bending)

    def choose(self, ref: ProgressReference, obs: ObservationDict) -> list[Candidate]:
        """The cheapest collision-free candidate of every segment.

        A segment without any collision-free candidate keeps its current knots, with an infinite
        cost.

        Args:
            ref: The current reference, through all gates of the sequence.
            obs: The current observation, with all gates and obstacles revealed.

        Returns:
            One candidate per segment, ordered like self._segments_indices.
        """
        progress = self._segment_progress(ref, obs, N=64)
        chosen = []
        for i, (s, knots) in enumerate(zip(progress, self._segment_knots(ref, obs))):
            best = min(self.candidates(i, ref, s, knots, obs), key=lambda c: c.cost)
            if not np.isfinite(best.cost):
                best = Candidate(i, (), self._segment_reference(ref, *knots), np.inf)
            chosen.append(best)
        return chosen

    def optimize(self, ref: ProgressReference, obs: ObservationDict) -> ProgressReference:
        """Reference with the chosen side for every obstacle, in every lap ahead of the drone.

        Args:
            ref: The current reference, through all gates of the sequence.
            obs: The current observation, with all gates and obstacles revealed.

        Returns:
            The new reference.
        """
        assert np.all(obs["obstacles_visited"]) and np.all(obs["gates_visited"])
        return self._write_back(ref, obs, self.choose(ref, obs))

    def _write_back(
        self, ref: ProgressReference, obs: ObservationDict, chosen: list[Candidate]
    ) -> ProgressReference:
        """Insert the chosen candidates into every occurrence of their segment ahead of the drone.

        In every such occurrence, the knots from avoiding obstacles are replaced by the chosen
        candidate's, while the occurrence's own knots from avoiding gate frames are kept; both are
        ordered by their progress on that occurrence. Occurrences the drone has already started
        are left as they are: the tracker carries the drone's progress over to the new reference,
        so the path behind and under the drone must keep its length.

        Args:
            ref: The current reference, through all gates of the sequence.
            obs: The current observation.
            chosen: One candidate per segment, see `choose`. Infinite cost leaves it unchanged.

        Returns:
            The new reference.
        """
        gate_slots = ref._get_gate_slots()
        segment_of = {seg: i for i, seg in enumerate(self._segments_indices)}
        pairs = list(map(tuple, self._sequence_pairs(obs).tolist()))
        n_passed = int(obs["n_gates_passed"])

        p, v, a, labels = ref._p, ref._v, ref._a, ref._pt_labels
        # Knots up to and including the first gate stay as they are
        parts = [
            (
                p[: gate_slots[0] + 1],
                v[: gate_slots[0] + 1],
                a[: gate_slots[0] + 1],
                labels[: gate_slots[0] + 1],
            )
        ]
        for j, pair in enumerate(pairs):
            k0, k1 = gate_slots[j], gate_slots[j + 1]
            inner = np.arange(k0 + 1, k1)
            cand = chosen[segment_of[pair]]
            if j >= n_passed and np.isfinite(cand.cost):  # ahead of the drone
                gate_extra = inner[labels[inner] == ProgressReference.GATE_EXTRA_LABEL]
                c_labels = cand.ref._pt_labels
                new = np.flatnonzero(c_labels == ProgressReference.OBSTACLE_EXTRA_LABEL)
                # Order by progress on this occurrence: the new knots by their closest point
                s = np.linspace(ref.s_knots[k0], ref.s_knots[k1], 64)
                new_s = s[la.norm(ref(s)[None] - cand.ref._p[new, None], axis=-1).argmin(axis=1)]
                order = np.argsort(np.concatenate([ref.s_knots[gate_extra], new_s]), kind="stable")
                parts.append(
                    tuple(
                        np.concatenate([old[gate_extra], new_arr[new]])[order]
                        for old, new_arr in (
                            (p, cand.ref._p),
                            (v, cand.ref._v),
                            (a, cand.ref._a),
                            (labels, c_labels),
                        )
                    )
                )
            else:
                parts.append((p[inner], v[inner], a[inner], labels[inner]))
            parts.append((p[k1 : k1 + 1], v[k1 : k1 + 1], a[k1 : k1 + 1], labels[k1 : k1 + 1]))
        # Knots after the last gate stay as they are
        last = gate_slots[len(pairs)] + 1
        parts.append((p[last:], v[last:], a[last:], labels[last:]))

        new_p, new_v, new_a, new_labels = (np.concatenate(x) for x in zip(*parts))
        return ProgressReference(new_p, new_v, new_a, new_labels, ref._tangent_scale, M=ref._M)
