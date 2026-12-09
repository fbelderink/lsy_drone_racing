"""Observation of the policies and state of the MPC, computed from the env's observation.

All functions take one drone's observation (no batch axis) as JAX arrays; use `jax.vmap` for
batches. The observation vector follows the paper (Sec. IV-A): velocity, rotation matrix, the
corners of the next gate relative to the drone and of the gate after it relative to the next
gate's corners, extended by the obstacles near the path through these two gates.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import Array

GATE_HALF_OPENING = 0.2  # Half the side of the square gate opening in m
N_OBSTACLES = 2  # Obstacles in the observation
# Obstacles count as near the path if their xy distance to the polyline drone -> next gate -> gate
# after next is below this (m). The poles are 3 cm thick and the gate frames 0.72 m wide.
OBSTACLE_PATH_DISTANCE = 1.0
N_OBS = 3 + 9 + 12 + 12 + 3 * N_OBSTACLES


def quat_to_matrix(quat: Array) -> Array:
    """Rotation matrix of a scalar-last (xyzw) unit quaternion.

    Args:
        quat: Quaternion with shape (4,).

    Returns:
        The rotation matrix with shape (3, 3).
    """
    x, y, z, w = quat
    return jnp.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def matrix_to_rpy(rot: Array) -> Array:
    """Extrinsic xyz Euler angles (scipy's "xyz") of a rotation matrix R = Rz Ry Rx.

    Args:
        rot: Rotation matrix with shape (3, 3).

    Returns:
        Roll, pitch, yaw with shape (3,).
    """
    roll = jnp.arctan2(rot[2, 1], rot[2, 2])
    pitch = -jnp.arcsin(jnp.clip(rot[2, 0], -1.0, 1.0))
    yaw = jnp.arctan2(rot[1, 0], rot[0, 0])
    return jnp.stack((roll, pitch, yaw))


def rpy_rates(rpy: Array, ang_vel: Array) -> Array:
    """Euler angle rates from the body angular velocity (as `crazyflow`'s `ang_vel2rpy_rates`).

    Args:
        rpy: Roll, pitch, yaw with shape (3,).
        ang_vel: Angular velocity in the body frame with shape (3,).

    Returns:
        Roll, pitch and yaw rates with shape (3,).
    """
    sr, cr = jnp.sin(rpy[0]), jnp.cos(rpy[0])
    cp, tp = jnp.cos(rpy[1]), jnp.tan(rpy[1])
    W = jnp.array([[1.0, sr * tp, cr * tp], [0.0, cr, -sr], [0.0, sr / cp, cr / cp]])
    return W @ ang_vel


def mpc_state(obs: dict[str, Array]) -> Array:
    """The MPC's initial state [pos, rpy, vel, rpy rates], with the position relative to the drone.

    Args:
        obs: One drone's env observation.

    Returns:
        The state with shape (12,); its position is zero.
    """
    rpy = matrix_to_rpy(quat_to_matrix(obs["quat"]))
    return jnp.concatenate((jnp.zeros(3), rpy, obs["vel"], rpy_rates(rpy, obs["ang_vel"])))


def pass_frame(gate_quat: Array, direction: Array) -> Array:
    """Rotation of the gate's passing frame: its x-axis points in the passing direction.

    Args:
        gate_quat: Gate orientation (xyzw) with shape (4,).
        direction: 1 for a forward pass (along the gate's x-axis), -1 for a reverse pass.

    Returns:
        The rotation matrix with shape (3, 3); reverse passes turn the gate frame by pi about z.
    """
    flip = jnp.diag(jnp.array([direction, direction, 1.0]))
    return quat_to_matrix(gate_quat) @ flip


def gate_corners(gate_pos: Array, rot: Array) -> Array:
    """Corners of the gate opening in a fixed order of the passing frame.

    Args:
        gate_pos: Gate center with shape (3,).
        rot: Rotation of the passing frame with shape (3, 3).

    Returns:
        The corners with shape (4, 3).
    """
    h = GATE_HALF_OPENING
    local = jnp.array([[0.0, h, h], [0.0, -h, h], [0.0, -h, -h], [0.0, h, -h]])
    return gate_pos + local @ rot.T


def target_gates(obs: dict[str, Array]) -> tuple[Array, Array]:
    """Indices into the gate sequence of the next gate and the gate after it.

    Past the end of the sequence both stay at its last entry.

    Args:
        obs: One drone's env observation.

    Returns:
        The two sequence indices.
    """
    last = obs["gate_sequence"].shape[0] - 1
    first = jnp.minimum(obs["n_gates_passed"], last)
    return first, jnp.minimum(first + 1, last)


def gate_pose(obs: dict[str, Array], seq_index: Array) -> tuple[Array, Array]:
    """Center and passing frame of the gate at an index of the gate sequence.

    Args:
        obs: One drone's env observation.
        seq_index: Index into the gate sequence.

    Returns:
        Center with shape (3,) and passing-frame rotation with shape (3, 3).
    """
    gate = obs["gate_sequence"][seq_index]
    direction = obs["gate_sequence_direction"][seq_index].astype(jnp.float32)
    return obs["gates_pos"][gate], pass_frame(obs["gates_quat"][gate], direction)


def segment_distance(point: Array, start: Array, end: Array) -> Array:
    """Distance of a point to a line segment.

    Args:
        point: Point with shape (d,).
        start: Segment start with shape (d,).
        end: Segment end with shape (d,).

    Returns:
        The distance, a scalar.
    """
    seg = end - start
    t = jnp.clip(jnp.dot(point - start, seg) / jnp.maximum(jnp.dot(seg, seg), 1e-9), 0.0, 1.0)
    return jnp.linalg.norm(point - (start + t * seg))


def obstacle_features(obs: dict[str, Array], path: Array) -> Array:
    """The `N_OBSTACLES` obstacles nearest to a polyline, relative to the drone, with a mask.

    Args:
        obs: One drone's env observation.
        path: Polyline points with shape (3, 3): drone, next gate, gate after next.

    Returns:
        Per obstacle [dx, dy, near] with shape (3 * N_OBSTACLES,); far obstacles are all zero.
    """
    obstacles_xy = obs["obstacles_pos"][:, :2]
    path_xy = path[:, :2]

    def path_distance(point: Array) -> Array:
        return jnp.minimum(
            segment_distance(point, path_xy[0], path_xy[1]),
            segment_distance(point, path_xy[1], path_xy[2]),
        )

    distance = jax.vmap(path_distance)(obstacles_xy)
    # Pad with far placeholders so that tracks with fewer obstacles keep the observation size
    n_pad = max(N_OBSTACLES - obstacles_xy.shape[0], 0)
    distance = jnp.concatenate((distance, jnp.full(n_pad, jnp.inf)))
    rel_xy = jnp.concatenate((obstacles_xy - obs["pos"][:2], jnp.zeros((n_pad, 2))))
    nearest = jnp.argsort(distance)[:N_OBSTACLES]
    near = (distance[nearest] < OBSTACLE_PATH_DISTANCE).astype(jnp.float32)
    features = jnp.concatenate((rel_xy[nearest] * near[:, None], near[:, None]), axis=-1)
    return features.reshape(-1)


def policy_observation(obs: dict[str, Array]) -> Array:
    """The policy's observation vector (not normalized).

    Args:
        obs: One drone's env observation.

    Returns:
        [vel (3), rotation matrix (9), next gate corners - drone pos (12), corners of the gate
        after next - corners of the next gate (12), obstacle features] with shape (N_OBS,).
    """
    first, second = target_gates(obs)
    pos1, rot1 = gate_pose(obs, first)
    pos2, rot2 = gate_pose(obs, second)
    corners1 = gate_corners(pos1, rot1)
    corners2 = gate_corners(pos2, rot2)
    path = jnp.stack((obs["pos"], pos1, pos2))
    return jnp.concatenate(
        (
            obs["vel"],
            quat_to_matrix(obs["quat"]).reshape(-1),
            (corners1 - obs["pos"]).reshape(-1),
            (corners2 - corners1).reshape(-1),
            obstacle_features(obs, path),
        )
    )
