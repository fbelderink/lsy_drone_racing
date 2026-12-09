"""The pool of training paths on the device, see `generate_paths.py`.

The training environment draws an episode's path and start point from the pool at reset, and
reads the path ahead of the drone's progress as the policy's observation. Everything here works
on device arrays inside jitted code. Paths are indexed by point, `ds` meters apart: the point at
progress s has index round(s / ds).
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct
from jax import Array

if TYPE_CHECKING:
    from pathlib import Path


@struct.dataclass
class PathPool:
    """The paths of a pool, see `generate_paths.py` for the fields."""

    points: Array  # (N, P, 3)
    length: Array  # (N,) in meters, without the straight tail
    gate_s: Array  # (N, G) progress of every gate passage in meters
    gates_pos: Array  # (N, G, 3) gate positions in passage order
    gates_normal: Array  # (N, G, 3) gate normals in the direction of flight
    obstacles_pos: Array  # (N, O, 3)
    start_pos: Array  # (N, 3)
    ds: float = struct.field(pytree_node=False)  # spacing of the points in meters
    tail: float = struct.field(pytree_node=False)  # straight continuation after the end in meters

    @property
    def n_paths(self) -> int:
        """Number of paths N."""
        return self.points.shape[0]


def load_pool(*files: str | Path) -> PathPool:
    """Load one or several pools written by `generate_paths.py` onto the default device.

    Several pools, e.g. of different scenarios, are combined into one: the shorter ones are padded
    straight along their final direction to the longest number of points. Their shares in the
    combined pool are their numbers of paths. All pools must have the same `ds` and `tail`.
    """
    pools = []
    for file in files:
        with np.load(file) as d:
            meta = json.loads(str(d["meta"]))
            pools.append(({k: d[k] for k in d.files if k != "meta"}, meta))
    ds, tail = {m["ds"] for _, m in pools}, {m["tail"] for _, m in pools}
    if len(ds) > 1 or len(tail) > 1:
        raise ValueError(f"Pools with different ds {ds} or tail {tail} cannot be combined")
    n_points = max(p["points"].shape[1] for p, _ in pools)
    fields = {
        k: jnp.asarray(
            np.concatenate([_pad(p[k], n_points) if k == "points" else p[k] for p, _ in pools])
        )
        for k in pools[0][0]
    }
    return PathPool(**fields, ds=float(ds.pop()), tail=float(tail.pop()))


def _pad(points: np.ndarray, n_points: int) -> np.ndarray:
    """Continue paths (N, P, 3) straight along their final direction to n_points points."""
    step = points[:, -1:] - points[:, -2:-1]  # (N, 1, 3)
    k = np.arange(1, n_points - points.shape[1] + 1, dtype=points.dtype)[None, :, None]
    return np.concatenate((points, points[:, -1:] + k * step), axis=1)


def sample_starts(
    key: Array, pool: PathPool, n: int, end_margin: float = 0.0
) -> tuple[Array, Array]:
    """Draw n paths and a start progress on each, uniformly along the path.

    Args:
        key: JAX PRNG key.
        pool: The paths.
        n: Number of starts.
        end_margin: Distance in meters before the end of a path that starts must keep.

    Returns:
        The path indices (n,) and start progress in meters (n,).
    """
    key_path, key_s = jax.random.split(key)
    idx = jax.random.randint(key_path, (n,), 0, pool.n_paths)
    s_max = jnp.maximum(pool.length[idx] - end_margin, 0.0)
    return idx, jax.random.uniform(key_s, (n,)) * s_max


def point_index(pool: PathPool, s: Array) -> Array:
    """Index of the path point at progress s (meters), clipped to the stored points."""
    return jnp.clip(jnp.round(s / pool.ds).astype(jnp.int32), 0, pool.points.shape[1] - 1)


def window(pool: PathPool, idx: Array, s: Array, n_points: int, spacing: float) -> Array:
    """The path ahead of progress s: n_points points `spacing` meters apart, starting at s.

    Args:
        pool: The paths.
        idx: Path index, scalar (vmap for batches).
        s: Progress in meters on that path, scalar.
        n_points: Number of points.
        spacing: Distance between the points in meters, a multiple of the pool's `ds`.

    Returns:
        The points with shape (n_points, 3). Beyond the stored points, the last one repeats.
    """
    stride = round(spacing / pool.ds)
    if abs(stride * pool.ds - spacing) > 1e-6:
        raise ValueError(f"spacing {spacing} is not a multiple of the pool's ds {pool.ds}")
    i = point_index(pool, s) + stride * jnp.arange(n_points)
    return pool.points[idx, jnp.minimum(i, pool.points.shape[1] - 1)]


def start_state(pool: PathPool, idx: Array, s: Array) -> tuple[Array, Array]:
    """Position and unit tangent of the path at progress s, for placing the drone at a start."""
    i = point_index(pool, s)
    j = jnp.minimum(i + 1, pool.points.shape[1] - 1)
    tangent = pool.points[idx, j] - pool.points[idx, j - 1]
    return pool.points[idx, i], tangent / jnp.maximum(jnp.linalg.norm(tangent), 1e-9)
