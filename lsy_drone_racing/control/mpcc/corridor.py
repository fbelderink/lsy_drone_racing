"""Prismatic tunnel around the path, after Krinner, Romero et al., "MPCC++", RSS 2024 (Sec. IV-A).

The tunnel is a square cross-section centered on the path, with the same half-width W(theta) to the
sides and up and down. It is wide between gates and narrows to the gate opening at every gate, so
staying inside it keeps the drone clear of the gate frames while it is free to cut corners
elsewhere.

The cross-section's axes are gravity-aligned instead of the paper's Frenet-Serret frame: n is
horizontal and b points up, tilted by the path's climb. Unlike the Frenet-Serret frame, this is
defined on straight parts of the path, which is where the path passes the gates, and its axes
coincide with the axes of an upright gate's opening.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np

if TYPE_CHECKING:
    from jax import Array
    from numpy.typing import NDArray

    from lsy_drone_racing.control.mpcc.path import ArcLengthPath

WORLD_UP = jnp.array([0.0, 0.0, 1.0])
PANEL_THICKNESS = 0.002  # Half thickness in meters of the boxes that draw the tunnel's walls


def tunnel_frame(tangent: Array) -> tuple[Array, Array]:
    """Gravity-aligned axes of the tunnel's cross-section.

    Undefined for vertical tangents, which do not occur on the race tracks.

    Args:
        tangent: Unit path tangents with shape (..., 3).

    Returns:
        - The horizontal axis n = normalize(z x t) with shape (..., 3).
        - The upward axis b = t x n with shape (..., 3).
    """
    n = jnp.cross(WORLD_UP, tangent)
    n = n / jnp.linalg.norm(n, axis=-1, keepdims=True)
    return n, jnp.cross(tangent, n)


def tunnel_half_width_profile(
    path: ArcLengthPath,
    gate_progress: NDArray[np.floating],
    w_gate: float,
    w_nominal: float,
    d_mid: float,
    steepness: float,
) -> Array:
    """Half-width of the tunnel at every point of the path's grid.

    The half-width goes from w_gate at a gate to w_nominal away from gates along a sigmoid of the
    arc-length distance d to the nearest gate crossing:

        W = w_gate + (w_nominal - w_gate) * sigmoid((d - d_mid) / steepness)

    It is within 1 % of the change of w_gate for d <= d_mid - 5 * steepness.

    Args:
        path: The path, sampled on a uniform arc-length grid.
        gate_progress: Arc length in meters of every gate crossing with shape (n_gates,).
        w_gate: Half-width in meters at a gate.
        w_nominal: Half-width in meters away from gates.
        d_mid: Distance in meters from a gate at which the half-width is halfway between both.
        steepness: Length in meters over which the half-width changes.

    Returns:
        The half-widths in meters with the shape (N,) of the path's grid.
    """
    s = np.linspace(0.0, float(path.length), path.positions.shape[0])
    distance = np.min(np.abs(s[:, None] - np.asarray(gate_progress)[None, :]), axis=1)
    sigmoid = 1.0 / (1.0 + np.exp(-(distance - d_mid) / steepness))
    return jnp.asarray(w_gate + (w_nominal - w_gate) * sigmoid, dtype=jnp.float32)


def tunnel_barrier(e_n: Array, e_b: Array, half_width: Array, alpha: float) -> Array:
    """Soft barrier on the four walls of the tunnel (Eq. 7 and 14).

    Each wall is a halfspace constraint h >= 0, penalised by log(1 + exp(-alpha * h)), which is
    about 0 well inside, log(2) on the wall and grows linearly with slope alpha outside.

    Args:
        e_n: Position error along the horizontal tunnel axis n in meters with shape (...,).
        e_b: Position error along the upward tunnel axis b in meters with shape (...,).
        half_width: Half-width of the tunnel in meters with shape (...,).
        alpha: Slope of the barrier in 1/m.

    Returns:
        The barrier values summed over the four walls with shape (...,).
    """
    walls = jnp.stack((half_width - e_n, half_width + e_n, half_width - e_b, half_width + e_b))
    return jnp.sum(jax.nn.softplus(-alpha * walls), axis=0)


def tunnel_panels(
    positions: NDArray[np.floating],
    tangents: NDArray[np.floating],
    half_width: NDArray[np.floating],
    stride: int,
) -> tuple[NDArray[np.floating], NDArray[np.floating], NDArray[np.floating]]:
    """Thin boxes that cover the four walls of the square tunnel, for drawing it.

    The path is cut into segments of `stride` grid steps. Every segment gets one box per wall,
    centered on the wall at the segment's midpoint and oriented along the tunnel's frame there.

    Args:
        positions: Path positions on its grid with shape (N, 3).
        tangents: Unit path tangents with shape (N, 3).
        half_width: Tunnel half-width in meters on the grid with shape (N,).
        stride: Grid steps per segment.

    Returns:
        - Box centers with shape (4 M, 3), M = (N - 1) // stride segments.
        - Box orientations, columns (t, n, b), with shape (4 M, 3, 3).
        - Box half sizes along (t, n, b) with shape (4 M, 3).
    """
    start = np.arange(0, len(positions) - stride, stride)
    end = start + stride
    center = 0.5 * (positions[start] + positions[end])
    seg_length = np.linalg.norm(positions[end] - positions[start], axis=-1)
    tangent = tangents[start] + tangents[end]
    tangent /= np.linalg.norm(tangent, axis=-1, keepdims=True)
    n, b = (np.asarray(axis) for axis in tunnel_frame(jnp.asarray(tangent)))
    w = 0.5 * (half_width[start] + half_width[end])
    mats = np.stack((tangent, n, b), axis=-1)  # (M, 3, 3)

    pos, sizes = [], []
    thin = np.full_like(w, PANEL_THICKNESS)
    for axis, wall_size in ((n, (thin, w)), (b, (w, thin))):
        for sign in (1.0, -1.0):
            pos.append(center + sign * w[:, None] * axis)
            sizes.append(np.stack((0.5 * seg_length, *wall_size), axis=-1))
    return np.concatenate(pos), np.tile(mats, (4, 1, 1)), np.concatenate(sizes)


def drawn_tunnel_end(
    gate_progress: NDArray[np.floating], progress: float, path_length: float, n_gates: int
) -> float:
    """Progress up to which the tunnel is drawn: the n-th gate ahead of the drone.

    Args:
        gate_progress: Progress in meters of the gate crossings, increasing, with shape (G,).
        progress: The drone's progress in meters.
        path_length: Length of the path in meters.
        n_gates: Number of gates ahead to draw the tunnel through, 1 = only up to the next gate.

    Returns:
        The progress in meters of the n-th gate ahead, or the path's end if there are fewer gates
        left.
    """
    last = int(np.searchsorted(gate_progress, progress)) + n_gates - 1
    return float(gate_progress[last]) if last < len(gate_progress) else path_length
