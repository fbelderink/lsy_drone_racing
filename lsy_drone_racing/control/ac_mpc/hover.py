"""Hovering opponent: a drone that holds a point between the trained drone and its next gate.

It teaches the opponent LSTM the simplest interaction, flying around another drone in the way.
The point lies on the line from the trained drone's start to the center of its next gate, at a
random fraction of the way, shifted by a Gaussian offset. A PD controller holds the drone there.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp

from lsy_drone_racing.control.ac_mpc.model import hover_thrust
from lsy_drone_racing.control.ac_mpc.observation import matrix_to_rpy, quat_to_matrix

if TYPE_CHECKING:
    from jax import Array

    from lsy_drone_racing.control.ac_mpc.model import ModelParams

LINE_FRACTION = (0.3, 0.7)  # Uniform range of the hover point's fraction of the line
OFFSET_STD = 0.15  # Standard deviation of the Gaussian offset in each axis (m)
MIN_DISTANCE = 0.3  # Least distance from the start and before the gate's plane (m)
MIN_HEIGHT = 0.2  # Least height of the hover point (m)
LIMIT_MARGIN = 0.2  # Least distance from the track's safety limits (m)
KP = 10.0  # Position gain (1/s^2)
KD = 5.0  # Velocity gain (1/s)


def hover_point(
    key: Array, start: Array, gate_pos: Array, gate_rot: Array, low: Array, high: Array
) -> Array:
    """Random hover point between a drone's start and its next gate.

    The point is first kept at least `MIN_DISTANCE` before the gate's plane, then at least
    `MIN_DISTANCE` away from the start; where both cannot hold, the start wins. Finally it is kept
    `LIMIT_MARGIN` inside the safety limits and at least `MIN_HEIGHT` above the floor.

    Args:
        key: Random key.
        start: Start position of the trained drone with shape (3,).
        gate_pos: Center of its next gate with shape (3,).
        gate_rot: Rotation of that gate's passing frame with shape (3, 3).
        low: Lower safety limits with shape (3,).
        high: Upper safety limits with shape (3,).

    Returns:
        The hover point with shape (3,).
    """
    key_fraction, key_offset = jax.random.split(key)
    fraction = jax.random.uniform(key_fraction, minval=LINE_FRACTION[0], maxval=LINE_FRACTION[1])
    offset = OFFSET_STD * jax.random.normal(key_offset, (3,))
    point = start + fraction * (gate_pos - start) + offset
    # Before the gate: at most -MIN_DISTANCE along the passing direction
    along = jnp.dot(point - gate_pos, gate_rot[:, 0])
    point = point - jnp.maximum(along + MIN_DISTANCE, 0.0) * gate_rot[:, 0]
    # Away from the start: pushed out radially
    away = point - start
    distance = jnp.linalg.norm(away)
    direction = jnp.where(distance > 1e-6, away / jnp.maximum(distance, 1e-6), gate_rot[:, 0])
    point = jnp.where(distance < MIN_DISTANCE, start + MIN_DISTANCE * direction, point)
    low = jnp.concatenate((low[:2] + LIMIT_MARGIN, jnp.array([MIN_HEIGHT])))
    return jnp.clip(point, low, high - LIMIT_MARGIN)


def hover_action(drone_obs: dict[str, Array], target: Array, model: ModelParams) -> Array:
    """Attitude command of a PD controller that holds a drone at a point with zero yaw.

    Args:
        drone_obs: One drone's env observation with "pos", "vel" and "quat".
        target: Point to hold with shape (3,).
        model: Model parameters (gravity and hover thrust).

    Returns:
        The action [roll, pitch, yaw, thrust].
    """
    acc = KP * (target - drone_obs["pos"]) - KD * drone_obs["vel"]
    acc = acc + jnp.array([0.0, 0.0, model.gravity])
    z_axis = acc / jnp.linalg.norm(acc)
    y_axis = jnp.cross(z_axis, jnp.array([1.0, 0.0, 0.0]))
    y_axis = y_axis / jnp.linalg.norm(y_axis)
    x_axis = jnp.cross(y_axis, z_axis)
    rpy = matrix_to_rpy(jnp.stack((x_axis, y_axis, z_axis), axis=1))
    body_z = quat_to_matrix(drone_obs["quat"])[:, 2]
    thrust = hover_thrust(model) * jnp.dot(acc, body_z) / model.gravity
    return jnp.concatenate((rpy, thrust[None]))
