"""Train the recurrent AC-MPC policy with opponent networks for two-drone races.

Usage (phase 1: a hovering opponent, then phase 2: a mix of opponents; slow opponents are T2
policies fine-tuned with a thrust cap, see `train_ac_mpc.py --thrust_cap`):
    XLA_PYTHON_CLIENT_PREALLOCATE=false pixi run -e gpu python scripts/train_ac_mpc_lstm.py \
        --out ~/ac_mpc_runs/opp_nets/gru/hover \
        --init_from lsy_drone_racing/control/assets/ac_mpc_input64 --opponent_net gru \
        --opponent_width 32 --opponent_mix 0,0,1,0 --swap_prob 0.5 --race_rewards --hours 0.5
    XLA_PYTHON_CLIENT_PREALLOCATE=false pixi run -e gpu python scripts/train_ac_mpc_lstm.py \
        --out ~/ac_mpc_runs/opp_nets/gru/mix --init_from ~/ac_mpc_runs/opp_nets/gru/hover/best \
        --opponent_mix 0.45,0.45,0.1,0 --fixed_policies <cap0.75/best>,...,<cap0.95/best> \
        --swap_prob 0.5 --race_rewards --hours 5

`--opponent_mix` gives the shares of the worlds in which drone 1 is flown by the trained policy
itself (self-play), by one of the fixed policies `--fixed_policies` (drawn per world; in mid-track
starts it starts a bit closer to the gate, see `env.stagger_opponent`), hovers in drone 0's way
(`hover.py`), or is flown by the recurrent policy `--lstm_policy`. `--swap_prob` swaps the drones'
start positions, `--thrust_scale_prob` drains a drone's battery (`env.TrainEnv`), and
`--race_rewards` makes a gate pass's reward depend on the lead over the other drone, adds a bonus
for outlasting it, and raises the crash penalty (`reward.RewardConfig.race`).

`--init_from` is either a trained AC-MPC policy or a recurrent one. From an AC-MPC policy, its
actor, critic (including an own layer), exploration noise and observation statistics are taken
over (the statistics stay fixed), and for the first `freeze_minutes` only the new opponent networks
and their layers into the actor and critic train; these layers start at zero, so the policy starts
flying exactly like the AC-MPC policy. Afterwards everything trains, the copied parameters at
`kept_lr_scale` times the learning rate. From a recurrent policy, the training continues with all
its parameters and statistics. In both cases the exploration noise floor stays at its end value.

The opponent network (`--opponent_net mlp|rnn|gru|lstm`, `--opponent_width`) and the own layer
(`--own_width`; taken over from an AC-MPC policy that has one) are set when starting from an
AC-MPC policy; a recurrent policy keeps its own (`networks.RecurrentArch`).

Writes `metrics.jsonl`, `eval.jsonl`, the latest checkpoint and the best one (`best/`, by the win
rate of drone 0 from the track's start against `--eval_mix`, then its finish rate, gates and lap
time) to `--out`, as `train_ac_mpc.py` does.
"""

from __future__ import annotations

import json
import logging
import math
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
    RECURRENT_OPPONENT,
    ROLE_NAMES,
    TRACK_START_PROB,
    TrainEnv,
    race_settings,
)
from lsy_drone_racing.control.ac_mpc.evaluation import evaluate_recurrent_from_start, ranking_key
from lsy_drone_racing.control.ac_mpc.model import load_model_params
from lsy_drone_racing.control.ac_mpc.networks import (
    LSTM_WIDTH,
    OpponentKind,
    RecurrentArch,
    build_recurrent_actor,
)
from lsy_drone_racing.control.ac_mpc.opponents import policy_opponent, recurrent_opponent
from lsy_drone_racing.control.ac_mpc.ppo import PPOConfig, RunningStats, schedule_at
from lsy_drone_racing.control.ac_mpc.ppo_recurrent import RecurrentPPO, RecurrentTrainState
from lsy_drone_racing.control.ac_mpc.reward import RewardConfig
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


def resolve_arch(
    saved_meta: dict, kind: OpponentKind | None, width: int | None, own_width: int | None
) -> RecurrentArch:
    """The layers of the trained policy.

    Args:
        saved_meta: Settings of the policy to start from.
        kind: Opponent network from the command line, or None.
        width: Width of the opponent network from the command line, or None.
        own_width: Size of the own layer from the command line, or None.

    Returns:
        A recurrent policy's own layers, else the given ones (defaults: an LSTM-16, and the own
        layer of the AC-MPC policy to start from, if any).

    Raises:
        ValueError: If given layers differ from those of the policy to continue or start from.
    """
    if saved_meta["mode"] != checkpoint.RECURRENT_MODE:
        saved_own = saved_meta.get("own_width", 0)
        if saved_own and own_width not in (None, saved_own):
            raise ValueError(f"The policy to start from has an own layer of {saved_own}")
        return RecurrentArch(
            "lstm" if kind is None else kind,
            LSTM_WIDTH if width is None else width,
            saved_own if own_width is None else own_width,
        )
    arch = RecurrentArch.from_meta(saved_meta)
    given = (kind, width, own_width)
    if any(g not in (None, a) for g, a in zip(given, (arch.kind, arch.width, arch.own_width))):
        raise ValueError(f"The recurrent policy to continue has the layers {arch}")
    return arch


def role_summary(metrics: dict[str, float], n_fixed: int) -> dict[str, float]:
    """Per role of drone 1, the rates of the races from the track's start that ended in an update.

    Args:
        metrics: Metrics of `RecurrentPPO.update`, converted to floats.
        n_fixed: Number of fixed opponents.

    Returns:
        Win, collision and outlasted opponent-crash rates per role, and the win rate against each
        fixed opponent (`fixed<i>_won_rate`; NaN without races).
    """
    summary = {}
    for name in ROLE_NAMES:
        n = metrics[f"{name}_count"]
        for outcome in ("won", "collided", "opponent_crashed"):
            summary[f"{name}_{outcome}_rate"] = metrics[f"{name}_{outcome}"] / n if n else math.nan
    for i in range(n_fixed):
        n = metrics[f"fixed{i}_count"]
        summary[f"fixed{i}_won_rate"] = metrics[f"fixed{i}_won"] / n if n else math.nan
    return summary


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
    opponent_mix: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 0.0),
    fixed_policies: str | tuple[str, ...] = "lsy_drone_racing/control/assets/ac_mpc",
    lstm_policy: str = "lsy_drone_racing/control/assets/ac_mpc_lstm",
    eval_mix: tuple[float, float, float, float] | None = None,
    swap_prob: float = 0.0,
    thrust_scale_prob: float = 0.0,
    race_rewards: bool = False,
    opponent_net: OpponentKind | None = None,
    opponent_width: int | None = None,
    own_width: int | None = None,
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
        opponent_mix: Shares of the worlds with self-play, the fixed policies, hover, and the
            recurrent policy.
        fixed_policies: Checkpoint directories of the fixed opponent policies (comma-separated);
            a policy trained with a thrust cap flies with it.
        lstm_policy: Checkpoint directory of the recurrent opponent policy.
        eval_mix: Shares of the evaluation's worlds, as `opponent_mix`; default `opponent_mix`.
        swap_prob: Probability that the drones of a world swap their start positions (training
            and evaluation).
        thrust_scale_prob: Probability of a drained battery in a training world.
        race_rewards: Whether to add the race rewards and the higher crash penalty.
        opponent_net: Opponent network when starting from an AC-MPC policy (default "lstm").
        opponent_width: Width of the opponent network when starting from an AC-MPC policy
            (default 16).
        own_width: Size of the own observation's layer when starting from an AC-MPC policy
            (default: that policy's own layer, else none).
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
        ValueError: If `init_from` holds an AC-MLP policy, or layers are given that differ from
            those of the policy to continue or start from.
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    out_dir = Path(out).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    opponent_mix = tuple(float(share) for share in opponent_mix)
    eval_mix = opponent_mix if eval_mix is None else tuple(float(share) for share in eval_mix)
    cfg = load_config(REPO / "config" / config)
    model = load_model_params(cfg.sim.drone)
    freq = race_settings(cfg)[0]
    dt = 1.0 / freq
    saved, saved_meta = checkpoint.load(repo_path(init_from))
    recurrent = saved_meta["mode"] == checkpoint.RECURRENT_MODE
    if not recurrent and saved_meta["mode"] != "mpc":
        raise ValueError(f"Cannot start from a {saved_meta['mode']} policy")
    arch = resolve_arch(saved_meta, opponent_net, opponent_width, own_width)
    if isinstance(fixed_policies, str):
        fixed_policies = tuple(fixed_policies.split(","))
    horizon = saved_meta["horizon"]
    min_log_std = PPOConfig.min_log_std_end
    ppo_config = PPOConfig(
        min_log_std_start=min_log_std, min_log_std_end=min_log_std, minibatch_size=minibatch_size
    )

    rewards = RewardConfig.race() if race_rewards else RewardConfig()
    opponent = None
    if max(opponent_mix[FIXED_OPPONENT], eval_mix[FIXED_OPPONENT]) > 0:
        opponent = tuple(policy_opponent(repo_path(p), (1,)) for p in fixed_policies)
    lstm_opponent = None
    if max(opponent_mix[RECURRENT_OPPONENT], eval_mix[RECURRENT_OPPONENT]) > 0:
        lstm_opponent = recurrent_opponent(repo_path(lstm_policy))

    def make_env(
        n: int, seed: int, track_start_prob: float, mix: tuple[float, ...], thrust_prob: float
    ) -> TrainEnv:
        return TrainEnv(
            cfg,
            n,
            seed,
            device,
            track_start_prob=track_start_prob,
            opponent=opponent,
            opponent_mix=mix,
            recurrent_opponent=lstm_opponent,
            swap_prob=swap_prob,
            thrust_scale_prob=thrust_prob,
            rewards=rewards,
        )

    env = make_env(n_envs, seed, TRACK_START_PROB, opponent_mix, thrust_scale_prob)
    actor, actor_mean = build_recurrent_actor(horizon, model, dt, arch.own_width)
    # The parameter groups need the parameters' structure, hence a first PPO to initialize them
    first_ppo = RecurrentPPO(env, actor, actor_mean, model, ppo_config, arch=arch)
    state = first_ppo.init(jax.random.key(seed))
    own_copied = not recurrent and saved_meta.get("own_width", 0) > 0
    groups = recurrent_param_groups(state.params, own_copied)
    ppo = RecurrentPPO(env, actor, actor_mean, model, ppo_config, groups, arch)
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
        "fixed_policies": list(fixed_policies),
        "lstm_policy": lstm_policy,
        "eval_mix": list(eval_mix),
        "swap_prob": swap_prob,
        "thrust_scale_prob": thrust_scale_prob,
        "rewards": rewards._asdict(),
        "freeze_minutes": 0.0 if recurrent else freeze_minutes,
        "kept_lr_scale": kept_lr_scale,
    } | arch.to_meta()
    eval_env = make_env(eval_worlds, seed + EVAL_SEED_OFFSET, 1.0, eval_mix, 0.0)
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
            row |= episode_summary(metrics, freq) | role_summary(metrics, len(env.fixed_opponents))
            row |= metrics
            log.write(json.dumps(row) + "\n")
            log.flush()
            logger.info(
                "it %d  %.0f s  return %.2f  crash %.2f  miss %.2f  gates %.2f  finish %.3f  "
                "lap %.2f s  win %s  grad steps %.0f%s",
                iteration,
                row["elapsed"],
                row["mean_return"],
                row["crash_rate"],
                row["miss_rate"],
                row["mean_gates"],
                row["finish_rate"],
                row["lap_time"],
                " ".join(f"{row[f'{name}_won_rate']:.2f}" for name in ROLE_NAMES),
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
                    "eval it %d  win %.3f  finish %.3f  lap %.2f s  gates %.2f",
                    iteration,
                    result["win_rate"],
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
