"""Racing reward of the paper (Eq. 10), with extra terms for gate misses, takeoff and climbing.

All functions work on one drone (no batch axis); use `jax.vmap` for batches.
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
from jax import Array

CRASH_REWARD = -10.0
MISS_REWARD = -5.0
GATE_REWARD = 10.0
FINISH_REWARD = 10.0
PROGRESS_COEF = 1.5  # Weight of the progress towards the target gate (1 in the paper)
BODY_RATE_COEF = 0.01
# Bonus for each of these heights (m) the first time the drone climbs to it in an episode, to
# guide the takeoff from the floor. Mid-track starts begin above them and get no bonus.
HEIGHT_MILESTONES = (0.1, 0.2, 0.4)
CLIMB_REWARD = 1.0
# A crossing of the target gate's plane counts as a miss if it is closer than this to the gate
# center (m) and outside the opening. Farther crossings of the infinite plane are elsewhere on the
# track. The gate frame reaches 0.36 m from the center, so a miss is in the air next to the gate.
MISS_RADIUS = 1.0


class Events(NamedTuple):
    """What happened in one env step."""

    passed: Array  # The target gate was passed
    finished: Array  # The last gate of the sequence was passed
    crashed: Array  # The drone was disabled without finishing (contact or position limits)
    missed: Array  # The target gate's plane was crossed next to its opening
    idle: Array  # The drone did not take off in time from the track's start


def plane_crossing(prev_pos: Array, pos: Array, gate_pos: Array, rot: Array) -> tuple[Array, Array]:
    """Whether a step crosses a gate's plane in the passing direction, and where.

    Args:
        prev_pos: Drone position before the step with shape (3,).
        pos: Drone position after the step with shape (3,).
        gate_pos: Gate center with shape (3,).
        rot: Rotation of the gate's passing frame with shape (3, 3).

    Returns:
        Whether the plane was crossed from -x to +x of the passing frame, and the distance of the
        crossing point from the gate center (only meaningful if crossed).
    """
    prev_local = rot.T @ (prev_pos - gate_pos)
    local = rot.T @ (pos - gate_pos)
    crossed = (prev_local[0] < 0) & (local[0] > 0)
    alpha = -prev_local[0] / jnp.where(crossed, local[0] - prev_local[0], 1.0)
    point = prev_local[1:] + alpha * (local[1:] - prev_local[1:])
    return crossed, jnp.linalg.norm(point)


def new_milestones(max_height: Array, height: Array) -> Array:
    """Number of height milestones reached for the first time in a step.

    Args:
        max_height: Highest height of the episode before the step (m), a scalar.
        height: Height after the step (m), a scalar.

    Returns:
        The number of milestones in (max_height, height], a scalar.
    """
    milestones = jnp.asarray(HEIGHT_MILESTONES)
    return jnp.sum((milestones > max_height) & (milestones <= height))


def step_reward(
    prev_pos: Array, pos: Array, target_pos: Array, ang_vel: Array, climb: Array, events: Events
) -> Array:
    """Reward of one step.

    As in the paper, the cases are exclusive: crash or idle start (added here, penalized like a
    crash), finish, gate pass, miss (added here), and otherwise the weighted progress towards the
    target gate's center minus a body-rate penalty. Unless the step ends in a crash or an idle
    start, the climb bonus (added here) comes on top.

    Args:
        prev_pos: Drone position before the step with shape (3,).
        pos: Drone position after the step with shape (3,); invalid after a crash.
        target_pos: Center of the gate that was the target before the step with shape (3,).
        ang_vel: Body angular velocity after the step with shape (3,).
        climb: Number of height milestones reached for the first time in the step, a scalar.
        events: What happened in the step.

    Returns:
        The reward, a scalar.
    """
    progress = jnp.linalg.norm(target_pos - prev_pos) - jnp.linalg.norm(target_pos - pos)
    dense = PROGRESS_COEF * progress - BODY_RATE_COEF * jnp.linalg.norm(ang_vel)
    reward = jnp.where(events.missed, MISS_REWARD, dense)
    reward = jnp.where(events.passed, GATE_REWARD, reward)
    reward = jnp.where(events.finished, FINISH_REWARD, reward)
    reward = reward + CLIMB_REWARD * climb
    return jnp.where(events.crashed | events.idle, CRASH_REWARD, reward)
