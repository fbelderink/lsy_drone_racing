"""Evaluation of a policy during training: laps from the track's start, without exploration noise.

The evaluation runs in a `TrainEnv` whose episodes all start at the track's start, so it counts
crashes, leaving the safety limits and not taking off as failures, as the training does. Its
reset is seeded, so every evaluation flies the same randomized tracks.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, NamedTuple

import jax
import jax.numpy as jnp

from lsy_drone_racing.control.ac_mpc.env import MAX_EPISODE_STEPS
from lsy_drone_racing.control.ac_mpc.model import denormalize_action

if TYPE_CHECKING:
    from collections.abc import Callable

    from jax import Array

    from lsy_drone_racing.control.ac_mpc.env import TrainEnv
    from lsy_drone_racing.control.ac_mpc.model import ModelParams
    from lsy_drone_racing.control.ac_mpc.ppo import RunningStats


class EvalResult(NamedTuple):
    """Outcome of the first episode of every agent (drone of a world)."""

    finish_rate: Array
    lap_time: Array  # Mean lap time of the finished episodes (s), NaN without finishes
    mean_gates: Array  # Mean gates passed


def ranking_key(finish_rate: float, mean_gates: float, lap_time: float) -> tuple[float, ...]:
    """Key to rank evaluations: the finish rate, then the gates, then the shorter lap.

    Args:
        finish_rate: Share of finished laps.
        mean_gates: Mean gates passed.
        lap_time: Mean lap time of the finished laps (s), NaN without finishes.

    Returns:
        A tuple that compares larger for better policies.
    """
    return finish_rate, mean_gates, -lap_time if math.isfinite(lap_time) else -math.inf


class _Progress(NamedTuple):
    """Outcome of each agent's first episode so far, each with shape (n_agents,)."""

    running: Array
    finished: Array
    gates: Array
    steps: Array


def evaluate_from_start(
    env: TrainEnv,
    policy_mean: Callable[[dict, Array, Array], Array],
    model: ModelParams,
    params: dict,
    obs_stats: RunningStats,
) -> EvalResult:
    """Fly one episode per agent from the track's start with the policy mean.

    Jit with `env`, `policy_mean` and `model` bound (e.g. with `functools.partial`).

    Args:
        env: Evaluation env with `track_start_prob` = 1.
        policy_mean: `mean(params, obs, mpc_state)` of a batch, in normalized action space.
        model: Model parameters (action limits).
        params: Network parameters.
        obs_stats: Observation statistics of the training.

    Returns:
        The finish rate, the mean lap time and the mean number of gates passed.
    """

    def step(carry: tuple, _: None) -> tuple[tuple, None]:
        state, progress = carry
        obs, mpc_state = env.observe(state)
        mean = policy_mean(params, obs_stats.normalize(obs), mpc_state)
        state, _, info = env.step(state, denormalize_action(mean, model))
        ends = progress.running & info.done
        progress = _Progress(
            running=progress.running & ~info.done,
            finished=progress.finished | (ends & info.finished),
            gates=jnp.where(ends, info.gates_passed, progress.gates),
            steps=jnp.where(ends, info.steps, progress.steps),
        )
        return (state, progress), None

    n = env.n_agents
    start = _Progress(
        running=jnp.ones(n, dtype=bool),
        finished=jnp.zeros(n, dtype=bool),
        gates=jnp.zeros(n, dtype=jnp.int32),
        steps=jnp.zeros(n, dtype=jnp.int32),
    )
    (_, progress), _ = jax.lax.scan(step, (env.reset(), start), None, length=MAX_EPISODE_STEPS)
    n_finished = progress.finished.sum()
    lap_steps = jnp.where(progress.finished, progress.steps, 0).sum()
    lap_time = jnp.where(n_finished > 0, lap_steps / jnp.maximum(n_finished, 1), jnp.nan)
    return EvalResult(
        finish_rate=n_finished / n, lap_time=lap_time * env.dt, mean_gates=progress.gates.mean()
    )
