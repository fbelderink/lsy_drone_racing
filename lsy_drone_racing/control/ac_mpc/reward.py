"""Racing reward of the paper (Eq. 10), with extra terms for gate misses, takeoff and climbing.

For races against another drone, `race_gate_reward` replaces the reward of a gate pass by one that
depends on the lead in passed gates, and `race_bonus` adds a reward for outlasting the other drone;
`RewardConfig` sets them and the crash penalty.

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
# Race against another drone: penalty of a crash, rewards of a gate pass by the lead in passed gates
# after it, and the bonus for the other drone's crash
RACE_CRASH_REWARD = -15.0
OVERTAKE_REWARD = 15.0
AHEAD_REWARD = 10.0
BEHIND_REWARD = 5.0
OPPONENT_CRASH_REWARD = 10.0


class RewardConfig(NamedTuple):
    """Weights of the reward terms that differ between trainings (defaults: no race rewards).

    The gate rewards replace the reward of a gate pass (and of the finish) while the other drone
    races; see `race_gate_reward`.
    """

    crash: float = CRASH_REWARD  # Crash and idle start
    overtake: float = GATE_REWARD  # Gate pass that takes the lead from a level race
    ahead: float = GATE_REWARD  # Gate pass that keeps the lead
    behind: float = GATE_REWARD  # Gate pass that leaves the drone behind or level
    opponent_crash: float = 0.0  # The other drone crashes while this one keeps racing

    @staticmethod
    def race() -> RewardConfig:
        """The rewards for races against another drone."""
        return RewardConfig(
            RACE_CRASH_REWARD, OVERTAKE_REWARD, AHEAD_REWARD, BEHIND_REWARD, OPPONENT_CRASH_REWARD
        )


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
    prev_pos: Array,
    pos: Array,
    target_pos: Array,
    ang_vel: Array,
    climb: Array,
    events: Events,
    crash_reward: float = CRASH_REWARD,
    pass_reward: Array | None = None,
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
        crash_reward: Reward of a crash or an idle start.
        pass_reward: Reward of a gate pass or the finish in this step, a scalar (e.g. from
            `race_gate_reward`); None for `GATE_REWARD` and `FINISH_REWARD`.

    Returns:
        The reward, a scalar.
    """
    progress = jnp.linalg.norm(target_pos - prev_pos) - jnp.linalg.norm(target_pos - pos)
    dense = PROGRESS_COEF * progress - BODY_RATE_COEF * jnp.linalg.norm(ang_vel)
    if pass_reward is None:
        pass_reward = jnp.where(events.finished, FINISH_REWARD, GATE_REWARD)
    reward = jnp.where(events.missed, MISS_REWARD, dense)
    reward = jnp.where(events.passed | events.finished, pass_reward, reward)
    reward = reward + CLIMB_REWARD * climb
    return jnp.where(events.crashed | events.idle, crash_reward, reward)


def race_gate_reward(
    lead_before: Array, lead_after: Array, opp_in_race: Array, finished: Array, config: RewardConfig
) -> Array:
    """Reward of a gate pass (or the finish) by the lead in passed gates over the other drone.

    While the other drone races, a pass that takes the lead (level before, ahead after) gets
    `overtake`, one that keeps it `ahead`, and one after which the drone is behind or level (also
    when both pass the same gate in one step) `behind`. Without a racing other drone (crashed,
    finished, hovering, or none), the pass gets the usual gate or finish reward.

    Args:
        lead_before: Own minus the other drone's passed gates before the step, a scalar.
        lead_after: The same after the step, a scalar.
        opp_in_race: Whether the other drone raced before the step (and races at all).
        finished: Whether this drone finished in the step.
        config: Reward weights.

    Returns:
        The reward of the pass, a scalar (only meaningful if the drone passed a gate).
    """
    alone = jnp.where(finished, FINISH_REWARD, GATE_REWARD)
    leading = jnp.where(lead_before > 0, config.ahead, config.overtake)
    race = jnp.where(lead_after > 0, leading, config.behind)
    return jnp.where(opp_in_race, race, alone)


def race_bonus(survived: Array, opp_crashed: Array, config: RewardConfig) -> Array:
    """Bonus of one step for outlasting the other drone, added to `step_reward`.

    It needs this drone to come through the step: no crash, gate miss or idle start. A collision
    that takes both drones out gives none; the other drone missing a gate or not taking off is no
    crash.

    Args:
        survived: Whether this drone neither crashed, missed a gate nor stayed idle in the step.
        opp_crashed: Whether the other drone crashed in the step.
        config: Reward weights.

    Returns:
        The bonus, a scalar.
    """
    return survived * config.opponent_crash * opp_crashed
