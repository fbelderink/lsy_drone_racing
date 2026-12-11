"""Evaluation of a policy during training: laps from the track's start, without exploration noise.

The evaluation runs in a `TrainEnv` whose episodes all start at the track's start, so it counts
crashes, leaving the safety limits and not taking off as failures, as the training does. Its
reset is seeded, so every evaluation flies the same randomized tracks. A lap is won if it finishes
and the other drone of the world (if any) had not finished before.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, NamedTuple

import jax
import jax.numpy as jnp

from lsy_drone_racing.control.ac_mpc.env import MAX_EPISODE_STEPS
from lsy_drone_racing.control.ac_mpc.model import denormalize_action
from lsy_drone_racing.control.ac_mpc.networks import zero_carry

if TYPE_CHECKING:
    from collections.abc import Callable

    from jax import Array

    from lsy_drone_racing.control.ac_mpc.env import EnvState, TrainEnv
    from lsy_drone_racing.control.ac_mpc.model import ModelParams
    from lsy_drone_racing.control.ac_mpc.ppo import RunningStats
    from lsy_drone_racing.control.ac_mpc.ppo_recurrent import RecurrentPPO

PolicyState = Any  # A policy's state between steps (a pytree), e.g. LSTM states


class EvalResult(NamedTuple):
    """Outcome of the first episode of every agent (drone of a world)."""

    finish_rate: Array
    lap_time: Array  # Mean lap time of the finished episodes (s), NaN without finishes
    mean_gates: Array  # Mean gates passed
    win_rate: Array  # Share of won laps; the finish rate without another racing drone


def ranking_key(
    finish_rate: float, mean_gates: float, lap_time: float, win_rate: float
) -> tuple[float, ...]:
    """Key to rank evaluations: the win rate, the finish rate, then the gates, then the shorter lap.

    Without another racing drone, every finish is a win, so the win rate adds nothing.

    Args:
        finish_rate: Share of finished laps.
        mean_gates: Mean gates passed.
        lap_time: Mean lap time of the finished laps (s), NaN without finishes.
        win_rate: Share of won laps.

    Returns:
        A tuple that compares larger for better policies.
    """
    lap_key = -lap_time if math.isfinite(lap_time) else -math.inf
    return win_rate, finish_rate, mean_gates, lap_key


class _Progress(NamedTuple):
    """Outcome of each agent's first episode so far, each with shape (n_agents,)."""

    running: Array
    finished: Array
    won: Array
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
        The finish rate, the mean lap time, the mean number of gates passed and the win rate.
    """

    def act(policy_state: None, state: EnvState) -> tuple[Array, None]:
        obs, mpc_state = env.observe(state)
        return policy_mean(params, obs_stats.normalize(obs), mpc_state), policy_state

    return fly_laps(env, act, None, model, jnp.ones(env.n_agents, dtype=bool))


def evaluate_recurrent_from_start(
    env: TrainEnv,
    ppo: RecurrentPPO,
    model: ModelParams,
    params: dict,
    obs_stats: RunningStats,
    opp_stats: RunningStats,
) -> EvalResult:
    """Fly one episode per agent from the track's start with the recurrent policy's mean.

    Only the agents of the first trained drone of each world count (drone 0 with an opponent mix).
    Jit with `env`, `ppo` and `model` bound.

    Args:
        env: Evaluation env with `track_start_prob` = 1 and two drones per world.
        ppo: The recurrent PPO, for its LSTM step and policy.
        model: Model parameters (action limits).
        params: Network parameters.
        obs_stats: Observation statistics of the training.
        opp_stats: Opponent input statistics of the training.

    Returns:
        The finish rate, the mean lap time, the mean number of gates passed and the win rate.
    """

    def act(carry: tuple[Array, Array], state: EnvState) -> tuple[Array, tuple[Array, Array]]:
        obs, mpc_state = env.observe(state)
        opp_obs, opp_racing, episode_start = env.observe_opponents(state)
        opp_obs = opp_stats.normalize(opp_obs)
        opp_active = opp_racing.astype(jnp.float32)
        carry, h = ppo.lstm_step(params, carry, episode_start, opp_obs, opp_active)
        mean, _ = ppo.recurrent_policy(params, obs_stats.normalize(obs), h, mpc_state)
        return mean, carry

    counted = jnp.arange(env.n_agents) % len(env.trained) == 0
    carry = zero_carry((env.n_agents,), ppo.arch.lstm_width)
    return fly_laps(env, act, carry, model, counted)


def fly_laps(
    env: TrainEnv,
    act: Callable[[PolicyState, EnvState], tuple[Array, PolicyState]],
    policy_state: PolicyState,
    model: ModelParams,
    counted: Array,
) -> EvalResult:
    """Fly one episode per agent from the track's start and summarize the counted agents.

    Args:
        env: Evaluation env with `track_start_prob` = 1.
        act: `act(policy_state, env_state) -> (normalized actions (n_agents, 4), policy_state)`.
        policy_state: Initial state of the policy (e.g. LSTM states), or None.
        model: Model parameters (action limits).
        counted: Agents that count in the result with shape (n_agents,).

    Returns:
        The finish rate, the mean lap time, the mean number of gates passed and the win rate.
    """

    def step(carry: tuple, _: None) -> tuple[tuple, None]:
        state, policy_state, progress = carry
        mean, policy_state = act(policy_state, state)
        state, _, info = env.step(state, denormalize_action(mean, model))
        ends = progress.running & info.done
        progress = _Progress(
            running=progress.running & ~info.done,
            finished=progress.finished | (ends & info.finished),
            won=progress.won | (ends & info.won),
            gates=jnp.where(ends, info.gates_passed, progress.gates),
            steps=jnp.where(ends, info.steps, progress.steps),
        )
        return (state, policy_state, progress), None

    n = env.n_agents
    start = _Progress(
        running=jnp.ones(n, dtype=bool),
        finished=jnp.zeros(n, dtype=bool),
        won=jnp.zeros(n, dtype=bool),
        gates=jnp.zeros(n, dtype=jnp.int32),
        steps=jnp.zeros(n, dtype=jnp.int32),
    )
    (_, _, progress), _ = jax.lax.scan(
        step, (env.reset(), policy_state, start), None, length=MAX_EPISODE_STEPS
    )
    finished = progress.finished & counted
    n_finished = finished.sum()
    lap_steps = jnp.where(finished, progress.steps, 0).sum()
    lap_time = jnp.where(n_finished > 0, lap_steps / jnp.maximum(n_finished, 1), jnp.nan)
    mean_gates = jnp.where(counted, progress.gates, 0).sum() / counted.sum()
    return EvalResult(
        finish_rate=n_finished / counted.sum(),
        lap_time=lap_time * env.dt,
        mean_gates=mean_gates,
        win_rate=(progress.won & counted).sum() / counted.sum(),
    )
