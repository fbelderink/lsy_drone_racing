"""Clearance of the drone to the gates and obstacles, for a stricter crash rule in training.

The clearance is the air gap between the drone and the collision geometry of the track objects
(`envs/assets/gate.xml`, `obstacle.xml`). The drone is a flat box around its center: horizontally
it reaches `DRONE_REACH`, the reach of the corners of the `cf21B_500` collision box (0.14 x 0.14 x
0.04 m) at any yaw, and vertically `DRONE_HALF_HEIGHT`; its tilt is ignored. The clearance is the
distance of the drone's center to the objects widened by these sizes (their Minkowski sum with the
drone box), so 0 means the drone may touch. Gates are the four collision boxes around the 0.4 m
opening and the stand below them, widened in the gate's frame, which assumes upright gates (rotated
about z only, as on all tracks up to level 2). Poles are vertical cylinders hanging down from the
obstacle position. A gate stacked onto a lower one has no stand (`RaceCoreEnv` deletes it):
`gate_stands` reads from the simulator's model which gates have one. The clearance functions take
one drone position and are vmappable.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from lsy_drone_racing.control.ac_mpc.observation import quat_to_matrix

if TYPE_CHECKING:
    from jax import Array
    from numpy.typing import NDArray

DRONE_REACH = 0.1  # Horizontal reach of the drone's collision box from its center (m)
DRONE_HALF_HEIGHT = 0.02  # m
DRONE_HALF_SIZE = jnp.array([DRONE_REACH, DRONE_REACH, DRONE_HALF_HEIGHT])
# Collision boxes of a gate in its own frame (x along the passing direction): centers and half
# sizes of the top, bottom, left and right bars of the frame and of the stand
GATE_BOX_CENTERS = jnp.array(
    [[0.0, 0.0, 0.28], [0.0, 0.0, -0.28], [0.0, -0.28, 0.0], [0.0, 0.28, 0.0], [0.0, 0.0, -0.86]]
)
GATE_BOX_HALF_SIZES = jnp.array(
    [
        [0.01, 0.36, 0.08],
        [0.01, 0.36, 0.08],
        [0.01, 0.08, 0.36],
        [0.01, 0.08, 0.36],
        [0.05, 0.05, 0.5],
    ]
)
POLE_RADIUS = 0.015  # m
STAND_INDEX = 4  # Row of the stand in GATE_BOX_CENTERS


def gate_stands(mj_model: mujoco.MjModel, n_gates: int) -> NDArray[np.bool_]:
    """Which gates of the simulator's model have a stand (stacked gates have none).

    Args:
        mj_model: The simulator's MuJoCo model, with gates named as in `RaceCoreEnv`.
        n_gates: Number of gates.

    Returns:
        A boolean array with shape (n_gates,).
    """
    geom = mujoco.mjtObj.mjOBJ_GEOM
    return np.array(
        [mujoco.mj_name2id(mj_model, geom, f"gate_stand:{i}") >= 0 for i in range(n_gates)]
    )


def box_distance(point: Array, center: Array, half_size: Array) -> Array:
    """Distance of a point to an axis-aligned box, 0 inside it.

    Args:
        point: Point with shape (3,).
        center: Box center with shape (3,).
        half_size: Half sizes of the box along each axis with shape (3,).

    Returns:
        The distance (m), a scalar.
    """
    outside = jnp.maximum(jnp.abs(point - center) - half_size, 0.0)
    return jnp.linalg.norm(outside)


def gate_distance(pos: Array, gate_pos: Array, gate_quat: Array, has_stand: Array) -> Array:
    """Air gap between the drone and one upright gate.

    Args:
        pos: Drone position in the world frame with shape (3,).
        gate_pos: Gate center with shape (3,).
        gate_quat: Gate orientation (xyzw) with shape (4,), a rotation about z.
        has_stand: Whether the gate has a stand, a boolean scalar.

    Returns:
        The gap to the closest of the gate's boxes (m, 0 when they may touch), a scalar.
    """
    local = quat_to_matrix(gate_quat).T @ (pos - gate_pos)
    distances = jax.vmap(box_distance, in_axes=(None, 0, 0))(
        local, GATE_BOX_CENTERS, GATE_BOX_HALF_SIZES + DRONE_HALF_SIZE
    )
    distances = distances.at[STAND_INDEX].set(jnp.where(has_stand, distances[STAND_INDEX], jnp.inf))
    return jnp.min(distances)


def pole_distance(pos: Array, obstacle_pos: Array) -> Array:
    """Air gap between the drone and one pole.

    Args:
        pos: Drone position in the world frame with shape (3,).
        obstacle_pos: The obstacle position, the top of the pole's axis, with shape (3,).

    Returns:
        The gap (m, 0 when they may touch), a scalar.
    """
    sideways = jnp.linalg.norm(pos[:2] - obstacle_pos[:2]) - POLE_RADIUS - DRONE_REACH
    above = pos[2] - obstacle_pos[2] - POLE_RADIUS - DRONE_HALF_HEIGHT
    return jnp.hypot(jnp.maximum(sideways, 0.0), jnp.maximum(above, 0.0))


def gate_clearance(pos: Array, gates_pos: Array, gates_quat: Array, stands: Array) -> Array:
    """Clearance of the drone to the closest gate.

    Args:
        pos: Drone position with shape (3,).
        gates_pos: Gate centers with shape (n_gates, 3).
        gates_quat: Gate orientations (xyzw) with shape (n_gates, 4).
        stands: Which gates have a stand with shape (n_gates,), see `gate_stands`.

    Returns:
        The smallest air gap between the drone and a gate (m).
    """
    distance = jax.vmap(gate_distance, in_axes=(None, 0, 0, 0))
    return jnp.min(distance(pos, gates_pos, gates_quat, stands))


def obstacle_clearance(pos: Array, obstacles_pos: Array) -> Array:
    """Clearance of the drone to the closest pole.

    Args:
        pos: Drone position with shape (3,).
        obstacles_pos: Obstacle positions with shape (n_obstacles, 3).

    Returns:
        The smallest air gap between the drone and a pole (m).
    """
    return jnp.min(jax.vmap(pole_distance, in_axes=(None, 0))(pos, obstacles_pos))


def too_close(
    pos: Array,
    gates_pos: Array,
    gates_quat: Array,
    stands: Array,
    obstacles_pos: Array,
    gate_margin: float,
    obstacle_margin: float,
) -> Array:
    """Whether the drone's clearance to a gate or a pole is below its margin.

    Args:
        pos: Drone position with shape (3,).
        gates_pos: Gate centers with shape (n_gates, 3).
        gates_quat: Gate orientations (xyzw) with shape (n_gates, 4).
        stands: Which gates have a stand with shape (n_gates,), see `gate_stands`.
        obstacles_pos: Obstacle positions with shape (n_obstacles, 3).
        gate_margin: Smallest allowed clearance to a gate (m).
        obstacle_margin: Smallest allowed clearance to a pole (m).

    Returns:
        A boolean scalar.
    """
    near_gate = gate_clearance(pos, gates_pos, gates_quat, stands) < gate_margin
    near_pole = obstacle_clearance(pos, obstacles_pos) < obstacle_margin
    return near_gate | near_pole
