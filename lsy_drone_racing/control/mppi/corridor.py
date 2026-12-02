"""Prismatic corridor around the reference path, after Krinner, Romero et al., "MPCC++", RSS 2024.

The corridor has a square cross-section centered on the path, with the same half-width W(s) to the
sides and up and down. It is wide between gates and narrows to the gate opening at every gate, so
staying inside it keeps the drone clear of the gate frames while it is free to cut corners
elsewhere.

The cross-section's axes are gravity-aligned instead of the paper's Frenet-Serret frame: n is
horizontal and b points up, tilted by the path's climb. Unlike the Frenet-Serret frame, this is
defined on straight parts of the path, which is where the path passes the gates, and its axes
coincide with the axes of an upright gate's opening.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np

if TYPE_CHECKING:
    from jax import Array
    from numpy.typing import NDArray

WORLD_UP = jnp.array([0.0, 0.0, 1.0])


@dataclass(frozen=True)
class CorridorParams:
    """Shape and cost of the corridor, see `half_width_profile` and `corridor_cost`."""

    # Clearance in meters to the gate opening's edge, beyond the drone's collision sphere
    margin: float = 0.005
    w_nominal: float = 0.4  # Half-width in meters away from gates
    # Distance in meters from a gate at which the half-width is halfway between gate and nominal,
    # and the length over which it changes. The half-width is within 1 % of its value at the gate
    # up to 0.1 m from the gate and back to nominal about 0.6 m from it
    d_mid: float = 0.35
    steepness: float = 0.05
    # Weight of the barrier, scaled from MPCC++ to the progress reward of `mppi/cost.py`
    weight: float = 5.0
    alpha: float = 1000.0  # Slope of the barrier in 1/m


def half_width_profile(
    s: NDArray[np.floating], s_gates: NDArray[np.floating], w_gate: float, params: CorridorParams
) -> NDArray[np.floating]:
    """Half-width of the corridor at the given progress values.

    The half-width goes from w_gate at a gate to w_nominal away from gates along a sigmoid of the
    distance d along the path to the nearest gate:

        W = w_gate + (w_nominal - w_gate) * sigmoid((d - d_mid) / steepness)

    Args:
        s: Progress values in meters with shape (P,).
        s_gates: Progress in meters at every gate with shape (n_gates,).
        w_gate: Half-width in meters at a gate.
        params: Shape of the corridor.

    Returns:
        The half-widths in meters with shape (P,).
    """
    distance = np.min(np.abs(s[:, None] - s_gates[None, :]), axis=1)
    sigmoid = 1.0 / (1.0 + np.exp(-(distance - params.d_mid) / params.steepness))
    return w_gate + (params.w_nominal - w_gate) * sigmoid


def corridor_frame(tangent: Array) -> tuple[Array, Array]:
    """Gravity-aligned axes of the corridor's cross-section.

    Both axes are 0 for zero tangents, which the path window has where it is clipped to the path's
    start, and for vertical tangents, which do not occur on the race tracks.

    Args:
        tangent: Unit path tangents with shape (..., 3).

    Returns:
        - The horizontal axis n = normalize(z x t) with shape (..., 3).
        - The upward axis b = t x n with shape (..., 3).
    """
    n = jnp.cross(WORLD_UP, tangent)
    n = n / jnp.maximum(jnp.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
    return n, jnp.cross(tangent, n)


def corridor_barrier(e_n: Array, e_b: Array, half_width: Array, alpha: float) -> Array:
    """Soft barrier on the four walls of the corridor (MPCC++, Eq. 7 and 14).

    Each wall is a halfspace constraint h >= 0, penalized by log(1 + exp(-alpha * h)), which is
    about 0 well inside, log(2) on the wall and grows linearly with slope alpha outside.

    Args:
        e_n: Offset from the path along the horizontal axis n in meters with shape (...,).
        e_b: Offset from the path along the upward axis b in meters with shape (...,).
        half_width: Half-width of the corridor in meters with shape (...,).
        alpha: Slope of the barrier in 1/m.

    Returns:
        The barrier values summed over the four walls with shape (...,).
    """
    walls = jnp.stack((half_width - e_n, half_width + e_n, half_width - e_b, half_width + e_b))
    return jnp.sum(jax.nn.softplus(-alpha * walls), axis=0)


def corridor_cost(
    pos: Array, path_window: Array, half_width: Array, nearest: Array, alpha: float
) -> Array:
    """Cost of leaving the corridor, summed over the rollout's states after the first.

    Every state is measured against the window point it was projected onto by
    `cost._track_path`. Not discounted, like a gate miss: the corridor keeps the drone clear of the
    gate frames wherever in the horizon they are.

    Args:
        pos: Positions of the rollout with shape (H + 1, 3).
        path_window: Points of the reference path with shape (P, 4), see `cost._track_path`.
        half_width: Half-width in meters of the corridor at every window point with shape (P,).
        nearest: Index (H,) of the window point of every state after the first.
        alpha: Slope of the barrier in 1/m.

    Returns:
        The scalar cost.
    """
    points = path_window[:, :3]
    tangents = jnp.diff(points, axis=0, append=2 * points[-1:] - points[-2:-1])
    tangents /= jnp.maximum(jnp.linalg.norm(tangents, axis=-1, keepdims=True), 1e-9)
    n, b = corridor_frame(tangents[nearest])
    offset = pos[1:] - points[nearest]
    e_n = jnp.sum(offset * n, axis=-1)
    e_b = jnp.sum(offset * b, axis=-1)
    return jnp.sum(corridor_barrier(e_n, e_b, half_width[nearest], alpha))
