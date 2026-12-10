"""Train the recurrent AC-MPC policy with an opponent LSTM for two-drone races.

Usage (phase 1: a hovering opponent, then phase 2: a mix of opponents):
    XLA_PYTHON_CLIENT_PREALLOCATE=false pixi run -e gpu python scripts/train_ac_mpc_lstm.py \
        --out ~/ac_mpc_runs/lstm/hover --init_from lsy_drone_racing/control/assets/ac_mpc \
        --opponent_mix 0,0,1 --hours 0.5
    XLA_PYTHON_CLIENT_PREALLOCATE=false pixi run -e gpu python scripts/train_ac_mpc_lstm.py \
        --out ~/ac_mpc_runs/lstm/mix --init_from ~/ac_mpc_runs/lstm/hover/best \
        --opponent_mix 0.5,0.3,0.2 --hours 5

`--opponent_mix` gives the shares of the worlds in which drone 1 is flown by the trained policy
itself (self-play), by the fixed policy `--t2_policy`, or hovers in drone 0's way (`hover.py`).

`--init_from` is either a trained AC-MPC policy or a recurrent one. From an AC-MPC policy, its
actor, critic, exploration noise and observation statistics are taken over (the statistics stay
fixed), and for the first `freeze_minutes` only the new opponent LSTM and its layers into the
actor and critic train; afterwards everything trains, the copied parameters at `kept_lr_scale`
times the learning rate. From a recurrent policy, the training continues with all its parameters and
statistics. In both cases the exploration noise floor stays at its end value.

Writes `metrics.jsonl`, `eval.jsonl`, the latest checkpoint and the best one (`best/`, by the finish
rate of drone 0 from the track's start, then gates, then lap time) to `--out`, as
`train_ac_mpc.py` does.
"""

from __future__ import annotations

import json
import logging
import time
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

import fire
import jax
import jax.numpy as jnp
from train_ac_mpc import EVAL_SEED_OFFSET, EVAL_WORLDS, FROZEN_COUNT, episode_summary

import lsy_drone_racing  # noqa: F401, sets SCIPY_ARRAY_API before crazyflow imports scipy
from lsy_drone_racing.control.ac_mpc import checkpoint
from lsy_drone_racing.control.ac_mpc.env import (
    FIXED_OPPONENT,
    TRACK_START_PROB,
    TrainEnv,
    race_settings,
)
from lsy_drone_racing.control.ac_mpc.evaluation import evaluate_recurrent_from_start, ranking_key
from lsy_drone_racing.control.ac_mpc.model import load_model_params
from lsy_drone_racing.control.ac_mpc.networks import build_recurrent_actor
from lsy_drone_racing.control.ac_mpc.opponents import policy_opponent
from lsy_drone_racing.control.ac_mpc.ppo import PPOConfig, RunningStats, schedule_at
from lsy_drone_racing.control.ac_mpc.ppo_recurrent import RecurrentPPO, RecurrentTrainState
from lsy_drone_racing.control.ac_mpc.warm_start import recurrent_param_groups, recurrent_params_from
from lsy_drone_racing.utils import load_config

if TYPE_CHECKING:
    from collections.abc import Callable

logger = logging.getLogger(__name__)
REPO = Path(__file__).parents[1]


def repo_path(path: str) -> Path:
    """A path given on the command line; relative paths are relative to the repository."""
    path = Path(path).expanduser()
    return path if path.is_absolute() else REPO / path


def restored_state(
    state: RecurrentTrainState, saved: dict, recurrent: bool, tx_init: Callable
) -> RecurrentTrainState:
    """The initial training state with the parameters and statistics of a saved policy.

    Args:
        state: Freshly initialized training state.
        saved: The saved checkpoint tree.
        recurrent: Whether the saved policy is recurrent (else an AC-MPC policy to take over).
        tx_init: The optimizer's init function.

    Returns:
        The training state.
    """
    mean, var = jnp.asarray(saved["obs_mean"]), jnp.asarray(saved["obs_var"])
    if recurrent:
        params = jax.tree.map(jnp.asarray, saved["params"])
        obs_stats = RunningStats(mean, var, jnp.asarray(saved["obs_count"]))
        opp_stats = RunningStats(
            jnp.asarray(saved["opp_mean"]),
            jnp.asarray(saved["opp_var"]),
            jnp.asarray(saved["opp_count"]),
        )
        state = state.replace(opp_stats=opp_stats)
    else:
        params = recurrent_params_from(saved["params"], state.params)
        obs_stats = RunningStats(mean, var, jnp.asarray(FROZEN_COUNT))
    state = state.replace(params=params, opt_state=tx_init(params), obs_stats=obs_stats)
    if "reward_var" in saved:
        reward_stats = RunningStats(
            jnp.zeros(1), jnp.asarray(saved["reward_var"]), jnp.asarray(saved["reward_count"])
        )
        state = state.replace(reward_stats=reward_stats)
    return state


def main(
    out: str,
    init_from: str,
    config: str = "multi_real_track.toml",
    opponent_mix: tuple[float, float, float] = (0.0, 0.0, 1.0),
    t2_policy: str = "lsy_drone_racing/control/assets/ac_mpc",
    hours: float = 0.5,
    n_envs: int = 1000,
    seed: int = 0,
    freeze_minutes: float = 10.0,
    kept_lr_scale: float = 1.0,
    checkpoint_minutes: float = 15.0,
    eval_minutes: float = 5.0,
    device: str = "gpu",
    minibatch_size: int = 25_000,
    eval_worlds: int = EVAL_WORLDS,
):
    """Train the recurrent policy until the time budget is used up.

    Args:
        out: Output directory for metrics and checkpoints.
        init_from: Checkpoint directory of a trained AC-MPC or recurrent policy to start from.
        config: Two-drone race config file name in `config/`.
        opponent_mix: Shares of the worlds with self-play, the fixed policy, and hover.
        t2_policy: Checkpoint directory of the fixed opponent policy.
        hours: Wall-clock budget, including compilation.
        n_envs: Parallel worlds; both drones of a world are agent rows.
        seed: Seed of the env and the new networks.
        freeze_minutes: Minutes in which the parameters taken over from an AC-MPC policy stay
            fixed (not used when continuing a recurrent policy).
        kept_lr_scale: Learning-rate factor of the taken-over parameters after `freeze_minutes`.
        checkpoint_minutes: Interval between checkpoints.
        eval_minutes: Interval between evaluations from the track's start.
        device: "gpu" or "cpu".
        minibatch_size: PPO minibatch size in steps; a multiple of the rollout length (250).
        eval_worlds: Worlds of the evaluation.

    Raises:
        ValueError: If `init_from` holds an AC-MLP policy.
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    out_dir = Path(out).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    opponent_mix = tuple(float(share) for share in opponent_mix)
    cfg = load_config(REPO / "config" / config)
    model = load_model_params(cfg.sim.drone)
    freq = race_settings(cfg)[0]
    dt = 1.0 / freq
    saved, saved_meta = checkpoint.load(repo_path(init_from))
    recurrent = saved_meta["mode"] == checkpoint.RECURRENT_MODE
    if not recurrent and saved_meta["mode"] != "mpc":
        raise ValueError(f"Cannot start from a {saved_meta['mode']} policy")
    horizon = saved_meta["horizon"]
    min_log_std = PPOConfig.min_log_std_end
    ppo_config = PPOConfig(
        min_log_std_start=min_log_std, min_log_std_end=min_log_std, minibatch_size=minibatch_size
    )

    def make_env(n: int, seed: int, track_start_prob: float) -> TrainEnv:
        opponent = None
        if opponent_mix[FIXED_OPPONENT] > 0:
            opponent = policy_opponent(repo_path(t2_policy), (1,))
        return TrainEnv(
            cfg,
            n,
            seed,
            device,
            track_start_prob=track_start_prob,
            opponent=opponent,
            opponent_mix=opponent_mix,
        )

    env = make_env(n_envs, seed, TRACK_START_PROB)
    actor, actor_mean = build_recurrent_actor(horizon, model, dt)
    # The parameter groups need the parameters' structure, hence a first PPO to initialize them
    state = RecurrentPPO(env, actor, actor_mean, model, ppo_config).init(jax.random.key(seed))
    ppo = RecurrentPPO(
        env, actor, actor_mean, model, ppo_config, recurrent_param_groups(state.params)
    )
    state = restored_state(state, saved, recurrent, ppo.tx.init)
    meta = {
        "mode": checkpoint.RECURRENT_MODE,
        "horizon": horizon,
        "dt": dt,
        "drone": cfg.sim.drone,
        "config": config,
        "n_envs": n_envs,
        "seed": seed,
        "hours": hours,
        "init_from": init_from,
        "opponent_mix": list(opponent_mix),
        "t2_policy": t2_policy,
        "freeze_minutes": 0.0 if recurrent else freeze_minutes,
        "kept_lr_scale": kept_lr_scale,
    }
    eval_env = make_env(eval_worlds, seed + EVAL_SEED_OFFSET, 1.0)
    evaluate = jax.jit(partial(evaluate_recurrent_from_start, eval_env, ppo, model))

    start = time.monotonic()
    budget = hours * 3600.0
    last_checkpoint = start
    last_eval = start - 60 * eval_minutes  # Evaluate the starting policy after the first update
    iteration = 0
    best_score = None

    def save(directory: Path, meta: dict) -> None:
        checkpoint.save(
            directory, state.params, state.obs_stats, meta, state.reward_stats, state.opp_stats
        )

    with (out_dir / "metrics.jsonl").open("a") as log, (out_dir / "eval.jsonl").open("a") as evals:
        while (elapsed := time.monotonic() - start) < budget:
            frozen = not recurrent and elapsed < 60 * freeze_minutes
            schedule = schedule_at(elapsed / budget, ppo_config)._replace(
                kept_scale=jnp.asarray(0.0 if frozen else kept_lr_scale)
            )
            state, metrics = ppo.update(state, schedule)
            metrics = {k: float(v) for k, v in jax.device_get(metrics).items()}
            iteration += 1
            env_steps = iteration * ppo_config.n_steps * n_envs
            row = {
                "iteration": iteration,
                "env_steps": env_steps,
                "elapsed": time.monotonic() - start,
                "lr": float(schedule.lr),
                "frozen": frozen,
            }
            row |= episode_summary(metrics, freq) | metrics
            log.write(json.dumps(row) + "\n")
            log.flush()
            logger.info(
                "it %d  %.0f s  return %.2f  crash %.2f  miss %.2f  gates %.2f  finish %.3f  "
                "lap %.2f s  grad steps %.0f%s",
                iteration,
                row["elapsed"],
                row["mean_return"],
                row["crash_rate"],
                row["miss_rate"],
                row["mean_gates"],
                row["finish_rate"],
                row["lap_time"],
                row["grad_steps"],
                "  (frozen)" if frozen else "",
            )
            if not jnp.isfinite(metrics["value_loss"]):
                raise FloatingPointError(f"Non-finite loss in iteration {iteration}")
            if time.monotonic() - last_eval > 60 * eval_minutes:
                result = evaluate(state.params, state.obs_stats, state.opp_stats)
                result = {k: float(v) for k, v in jax.device_get(result._asdict()).items()}
                eval_row = {"iteration": iteration, "env_steps": env_steps} | result
                eval_row["elapsed"] = time.monotonic() - start
                evals.write(json.dumps(eval_row) + "\n")
                evals.flush()
                logger.info(
                    "eval it %d  finish %.3f  lap %.2f s  gates %.2f",
                    iteration,
                    result["finish_rate"],
                    result["lap_time"],
                    result["mean_gates"],
                )
                if best_score is None or ranking_key(**result) > best_score:
                    best_score = ranking_key(**result)
                    best_meta = meta | {"iteration": iteration, "env_steps": env_steps}
                    save(out_dir / "best", best_meta | {f"eval_{k}": v for k, v in result.items()})
                last_eval = time.monotonic()
            if time.monotonic() - last_checkpoint > 60 * checkpoint_minutes:
                meta |= {"iteration": iteration, "env_steps": env_steps}
                save(out_dir, meta)
                last_checkpoint = time.monotonic()
    meta |= {"iteration": iteration, "env_steps": iteration * ppo_config.n_steps * n_envs}
    save(out_dir, meta)
    logger.info("Done after %d updates, checkpoint in %s", iteration, out_dir)


if __name__ == "__main__":
    fire.Fire(main)
