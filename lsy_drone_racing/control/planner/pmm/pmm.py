"""Minimum-time trajectories of a point mass through waypoints (PMM planner).

Binding of the planner by K. Teissing, M. Novosad, R. Penicka and M. Saska, "Real-Time Planning of
Minimum-Time Trajectories for Agile UAV Flight", IEEE RA-L 2024 (third_party/pmm_uav_planner).

The trajectory passes the waypoints in the given order. The velocities at the first and the last
waypoint are given, those at the others are optimized for the shortest total time. Every segment
between two waypoints is time-optimal for a point mass whose thrust acceleration is bounded in
norm, |a - g| <= max_acc_norm, with gravity pointing along -z. The waypoints themselves are fixed:
where to put them is up to the caller.

The C++ extension `_pmm` is built by `tools/setup_pmm.sh` when the pixi environment is activated.
The planner keeps gravity and drag as global state, which is set on every call, so calls must not
run concurrently in several threads.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

try:
    from lsy_drone_racing.control.planner.pmm import _pmm
except ImportError as e:  # pragma: no cover, depends on the build
    raise ImportError(
        "The PMM planner extension `_pmm` is not built. It is built by tools/setup_pmm.sh when the "
        "pixi environment is activated, see lsy_drone_racing/control/planner/pmm/CMakeLists.txt."
    ) from e

if TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class PMMSettings:
    """Settings of the velocity optimization, defaults from the upstream planner_config.yaml.

    The velocities at the waypoints are optimized by gradient descent on the total duration, first
    with per-axis acceleration limits, then with the thrust norm limit enforced by the limited
    thrust decomposition (LTD).
    """

    dT_precision: float = 1e-3  # Stop when the duration improves by less, in seconds
    gd_max_iter: int = 30  # Gradient descent iterations, first round
    gd_alpha: float = 10.0  # Gradient descent step size, first round
    gd_alpha_red_fctr: float = 0.2  # Step size reduction factor near a singularity, first round
    gd_alpha_min_thr: float = 1e-3  # An axis stops updating below this step size, first round
    td_max_iter: int = 20  # Iterations of the thrust decomposition
    td_acc_precision: float = 1e-2  # Thrust decomposition stops this close to the limit, in m/s^2
    second_round: bool = True  # Run the second round, with the thrust decomposition
    gd_max_iter_2nd: int = 10  # Gradient descent iterations, second round
    gd_alpha_2nd: float = 35.0  # Gradient descent step size, second round
    gd_alpha_red_fctr_2nd: float = 0.1  # Step size reduction factor, second round
    gd_alpha_min_thr_2nd: float = 1e-2  # An axis stops updating below this step size, second round


class SampledTrajectory(NamedTuple):
    """A trajectory sampled at a fixed period."""

    t: NDArray[np.floating]  # (T,) times in seconds from the start
    pos: NDArray[np.floating]  # (T, 3) positions in meters
    vel: NDArray[np.floating]  # (T, 3) velocities in m/s
    acc: NDArray[np.floating]  # (T, 3) accelerations in m/s^2, gravity included


class PMMTrajectory:
    """A planned trajectory: its duration, samples and the velocities at the waypoints."""

    def __init__(self, trajectory: _pmm.Trajectory):
        """Wrap a trajectory of the extension, see `plan_pmm`."""
        self._trajectory = trajectory

    @property
    def duration(self) -> float:
        """Total duration in seconds."""
        return float(self._trajectory.duration)

    def sample(self, dt: float) -> SampledTrajectory:
        """Sample the trajectory every dt seconds, starting at time 0.

        The last sample is the last full period before the end, so it can lie up to dt before the
        final waypoint.

        Args:
            dt: Sampling period in seconds.

        Returns:
            The samples.
        """
        return SampledTrajectory(*self._trajectory.sample(dt))

    def waypoint_velocities(self) -> NDArray[np.floating]:
        """Velocities at the waypoints with shape (N, 3), including the given first and last."""
        return self._trajectory.waypoint_velocities()

    def waypoint_positions(self) -> NDArray[np.floating]:
        """Positions of the waypoints with shape (N, 3), as passed to `plan_pmm`."""
        return self._trajectory.waypoint_positions()


def plan_pmm(
    waypoints: ArrayLike,
    start_vel: ArrayLike,
    end_vel: ArrayLike,
    max_acc_norm: float,
    max_vel_norm: float,
    gravity: float = 9.81,
    drag: ArrayLike | None = None,
    settings: PMMSettings = PMMSettings(),
    verbose: bool = False,
) -> PMMTrajectory:
    """Plan the minimum-time trajectory through the waypoints.

    Args:
        waypoints: Positions to pass in order with shape (N, 3), N >= 2. The first one is the start.
        start_vel: Velocity at the first waypoint with shape (3,).
        end_vel: Velocity at the last waypoint with shape (3,).
        max_acc_norm: Largest thrust acceleration in m/s^2, i.e. |a - g|, gravity not included.
        max_vel_norm: Largest speed in m/s.
        gravity: Gravitational acceleration in m/s^2, positive, acting along -z.
        drag: Linear drag coefficients per axis with shape (3,), positive, or None for no drag.
        settings: Settings of the velocity optimization.
        verbose: Print the planner's console output instead of discarding it.

    Returns:
        The trajectory.

    Raises:
        ValueError: If an input has the wrong shape.
        RuntimeError: If the planner finds no feasible trajectory.
    """
    waypoints = np.asarray(waypoints, dtype=np.float64)
    start_vel, end_vel = (np.asarray(v, dtype=np.float64) for v in (start_vel, end_vel))
    if waypoints.ndim != 2 or waypoints.shape[1] != 3 or len(waypoints) < 2:
        raise ValueError(f"waypoints must have shape (N, 3) with N >= 2, got {waypoints.shape}")
    if start_vel.shape != (3,) or end_vel.shape != (3,):
        raise ValueError(f"velocities must have shape (3,), got {start_vel.shape}, {end_vel.shape}")
    drag_coeffs = np.zeros(3) if drag is None else np.asarray(drag, dtype=np.float64)
    trajectory = _pmm.plan(
        waypoints,
        start_vel,
        end_vel,
        float(max_acc_norm),
        float(max_vel_norm),
        float(gravity),
        drag_coeffs,
        drag is not None,
        settings.dT_precision,
        settings.gd_max_iter,
        settings.gd_alpha,
        settings.gd_alpha_red_fctr,
        settings.gd_alpha_min_thr,
        settings.td_max_iter,
        settings.td_acc_precision,
        settings.second_round,
        settings.gd_max_iter_2nd,
        settings.gd_alpha_2nd,
        settings.gd_alpha_red_fctr_2nd,
        settings.gd_alpha_min_thr_2nd,
        verbose,
    )
    return PMMTrajectory(trajectory)
