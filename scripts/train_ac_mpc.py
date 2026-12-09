"""Train AC-MPC (cost map + differentiable MPC) or the AC-MLP baseline with PPO for a time budget.

Usage:
    XLA_PYTHON_CLIENT_PREALLOCATE=false pixi run -e gpu python scripts/train_ac_mpc.py \
        --mode mpc --out ~/ac_mpc_runs/mpc --hours 5

Writes `metrics.jsonl` (one line per PPO update) and the latest checkpoint (`policy.msgpack`,
`meta.json`) to `--out`, and the policy with the best mean episode return over `BEST_WINDOW`
updates to `--out/best`. The learning rate decays linearly from the first to the last update of
the budget.
"""

from __future__ import annotations

import json
import logging
import math
import time
from collections import deque
from pathlib import Path

import fire
import jax

import lsy_drone_racing  # noqa: F401, sets SCIPY_ARRAY_API before crazyflow imports scipy
from lsy_drone_racing.control.ac_mpc import checkpoint
from lsy_drone_racing.control.ac_mpc.env import TrainEnv
from lsy_drone_racing.control.ac_mpc.model import load_model_params
from lsy_drone_racing.control.ac_mpc.networks import build_actor
from lsy_drone_racing.control.ac_mpc.ppo import PPO, PPOConfig
from lsy_drone_racing.utils import load_config

logger = logging.getLogger(__name__)
REPO = Path(__file__).parents[1]
INIT_LOG_STD = {"mpc": -1.2, "mlp": -0.5}  # Paper, Table II
BEST_WINDOW = 20  # Updates over which the mean episode return of the best checkpoint is taken


def episode_summary(metrics: dict[str, float], freq: int) -> dict[str, float]:
    """Per-episode means from the sums over the episodes that ended in one update.

    Gates, finish rate and lap time only count the episodes that started at the track's start.

    Args:
        metrics: Metrics of `PPO.update`, converted to floats.
        freq: Env frequency in Hz.

    Returns:
        The means (NaN without episodes or finishes).
    """
    n = metrics["count"]
    n_start = metrics["start_count"]
    finished = metrics["start_finished"]
    return {
        "episodes": n,
        "mean_return": metrics["returns"] / n if n else math.nan,
        "crash_rate": metrics["crashed"] / n if n else math.nan,
        "miss_rate": metrics["missed"] / n if n else math.nan,
        "idle_rate": metrics["idle"] / n if n else math.nan,
        "outside_rate": metrics["outside"] / n if n else math.nan,
        "mean_gates": metrics["start_gates"] / n_start if n_start else math.nan,
        "finish_rate": finished / n_start if n_start else math.nan,
        "lap_time": metrics["start_finish_steps"] / finished / freq if finished else math.nan,
    }


def main(
    out: str,
    mode: str = "mpc",
    config: str = "real_track.toml",
    hours: float = 5.0,
    n_envs: int = 1000,
    seed: int = 0,
    horizon: int = 2,
    checkpoint_minutes: float = 15.0,
    device: str = "gpu",
):
    """Train a policy until the time budget is used up.

    Args:
        out: Output directory for metrics and the checkpoint.
        mode: "mpc" for AC-MPC, "mlp" for AC-MLP.
        config: Race config file name in `config/`.
        hours: Wall-clock budget, including compilation.
        n_envs: Parallel worlds; n_envs * 250 must be a multiple of the minibatch size 25 000.
        seed: Seed of the env and the networks.
        horizon: MPC stages T.
        checkpoint_minutes: Interval between checkpoints.
        device: "gpu" or "cpu".
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    out_dir = Path(out).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_config(REPO / "config" / config)
    model = load_model_params(cfg.sim.drone)
    dt = 1.0 / cfg.env.freq
    ppo_config = PPOConfig(init_log_std=INIT_LOG_STD[mode])
    env = TrainEnv(cfg, n_envs, seed, device)
    actor, actor_mean = build_actor(mode, horizon, model, dt)
    ppo = PPO(env, actor, actor_mean, model, ppo_config)
    meta = {
        "mode": mode,
        "horizon": horizon,
        "dt": dt,
        "drone": cfg.sim.drone,
        "config": config,
        "n_envs": n_envs,
        "seed": seed,
        "hours": hours,
    }

    start = time.monotonic()
    budget = hours * 3600.0
    state = ppo.init(jax.random.key(seed))
    last_checkpoint = start
    iteration = 0
    recent_returns = deque(maxlen=BEST_WINDOW)  # Sums of returns and episode counts
    best_return = -math.inf
    with (out_dir / "metrics.jsonl").open("a") as log:
        while (elapsed := time.monotonic() - start) < budget:
            frac = elapsed / budget
            lr = ppo_config.lr_start + (ppo_config.lr_end - ppo_config.lr_start) * frac
            state, metrics = ppo.update(state, lr)
            metrics = {k: float(v) for k, v in jax.device_get(metrics).items()}
            iteration += 1
            env_steps = iteration * ppo_config.n_steps * n_envs
            row = {
                "iteration": iteration,
                "env_steps": env_steps,
                "elapsed": time.monotonic() - start,
                "lr": lr,
            }
            row |= episode_summary(metrics, cfg.env.freq) | metrics
            log.write(json.dumps(row) + "\n")
            log.flush()
            logger.info(
                "it %d  steps %.2e  %.0f s  return %.2f  crash %.2f (outside %.2f)  miss %.2f  "
                "idle %.2f  gates %.2f  finish %.3f  lap %.2f s  log_std %.2f  grad steps %.0f",
                iteration,
                env_steps,
                row["elapsed"],
                row["mean_return"],
                row["crash_rate"],
                row["outside_rate"],
                row["miss_rate"],
                row["idle_rate"],
                row["mean_gates"],
                row["finish_rate"],
                row["lap_time"],
                row["log_std"],
                row["grad_steps"],
            )
            if not math.isfinite(metrics["value_loss"]):
                raise FloatingPointError(f"Non-finite loss in iteration {iteration}")
            recent_returns.append((metrics["returns"], metrics["count"]))
            window_return = sum(r for r, _ in recent_returns) / max(
                1.0, sum(c for _, c in recent_returns)
            )
            if len(recent_returns) == BEST_WINDOW and window_return > best_return:
                best_return = window_return
                best_meta = meta | {
                    "iteration": iteration,
                    "env_steps": env_steps,
                    "window_return": window_return,
                }
                checkpoint.save(out_dir / "best", state.params, state.obs_stats, best_meta)
            if time.monotonic() - last_checkpoint > 60 * checkpoint_minutes:
                meta |= {"iteration": iteration, "env_steps": env_steps}
                checkpoint.save(out_dir, state.params, state.obs_stats, meta)
                last_checkpoint = time.monotonic()
    meta |= {"iteration": iteration, "env_steps": iteration * ppo_config.n_steps * n_envs}
    checkpoint.save(out_dir, state.params, state.obs_stats, meta)
    logger.info("Done after %d updates, checkpoint in %s", iteration, out_dir)


if __name__ == "__main__":
    fire.Fire(main)
