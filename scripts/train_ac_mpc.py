"""Train AC-MPC (cost map + differentiable MPC) or the AC-MLP baseline with PPO for a time budget.

Usage:
    XLA_PYTHON_CLIENT_PREALLOCATE=false pixi run -e gpu python scripts/train_ac_mpc.py \
        --mode mpc --out ~/ac_mpc_runs/mpc --hours 5

Writes `metrics.jsonl` (one line per PPO update) and the latest checkpoint (`policy.msgpack`,
`meta.json`) to `--out`. Every `eval_minutes`, the policy mean flies one lap attempt from the
track's start in each of `EVAL_WORLDS` worlds (`evaluation.py`, one line in `eval.jsonl`); the
policy with the most finished laps (then the most gates, then the shortest lap) is kept in
`--out/best`. The learning rate and the lower bound of the exploration noise change linearly from
the first to the last update of the budget. With `--max_updates`, the budget is that number of
updates instead (`--hours` then only caps the run), so that runs on GPUs of different speed or load
train equally long.

With `--init_from`, an AC-MPC policy starts from a trained one (`warm_start.py`), possibly with
another horizon. Its output layer is first fitted to reproduce the trained policy's actions; then
the first `critic_updates` updates train only the critic, the next ones until `freeze_minutes`
also the output layer and the exploration noise, and afterwards the hidden layers too, at
`kept_lr_scale` times the learning rate. The exploration noise floor stays at its end value and
the observation statistics are kept fixed.

With `--imitate_from`, a policy of another shape (e.g. `--own_width 64`, a ReLU layer before the
MLP) first learns to imitate a trained AC-MPC policy (`imitation.py`, `--imitate full|front`, at
most `--imitate_minutes`), and then all its parameters train with PPO at the full learning rate.
The imitated policy is saved to `--out/imitated` and evaluated before the first update.

`--thrust_cap k` trains a drone with less maximal thrust: its thrust commands are clipped at k times
the limit, and the MPC's first input is bounded there (`ilqr.solve`). The cap is stored in the
checkpoint, and `checkpoint.load_policy` applies it, e.g. to slow opponents fine-tuned from T2:
    XLA_PYTHON_CLIENT_PREALLOCATE=false pixi run -e gpu python scripts/train_ac_mpc.py \
        --out ~/ac_mpc_runs/slow/cap0.8 --init_from lsy_drone_racing/control/assets/ac_mpc \
        --thrust_cap 0.8 --hours 1

`--dynamics so_rpy_rotor_drag` gives the MPC the model with thrust lag and drag; the env then
estimates the delayed thrust from the commands (`env.py`). `--clearance_gate m --clearance_obstacle
m` count coming closer than m to a gate or pole as a crash (`clearance.py`), also in the evaluation
that picks `best`. Both are stored in the checkpoint:
    XLA_PYTHON_CLIENT_PREALLOCATE=false pixi run -e gpu python scripts/train_ac_mpc.py \
        --out ~/ac_mpc_runs/rotor_drag/B --own_width 64 \
        --imitate_from lsy_drone_racing/control/assets/ac_mpc --imitate full \
        --dynamics so_rpy_rotor_drag --clearance_gate 0.03 --clearance_obstacle 0.05

With a multi-drone config (e.g. `multi_real_track.toml`), every world flies all its drones. An
opponent can fly some of them (`--opponent_drones`, default drone 1) and the policy the others:
`--opponent_policy <checkpoint dir>` (a trained policy, fast) or `--opponent_controller <file>`
(any controller file for multi-drone races in `control/`, e.g.
`attitude_mppi_mpcc_pp_spline_tuned_multi.py`; it runs in Python, so use few worlds, e.g.
`--n_envs 20 --minibatch_size 5000 --eval_worlds 20`).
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

import lsy_drone_racing  # noqa: F401, sets SCIPY_ARRAY_API before crazyflow imports scipy
from lsy_drone_racing.control.ac_mpc import checkpoint, imitation
from lsy_drone_racing.control.ac_mpc.env import TrainEnv, race_settings
from lsy_drone_racing.control.ac_mpc.evaluation import evaluate_from_start, ranking_key
from lsy_drone_racing.control.ac_mpc.model import SO_RPY, load_model_params
from lsy_drone_racing.control.ac_mpc.networks import Critic, build_actor
from lsy_drone_racing.control.ac_mpc.opponents import ControllerOpponent, policy_opponent
from lsy_drone_racing.control.ac_mpc.ppo import PPO, PPOConfig, RunningStats, schedule_at
from lsy_drone_racing.control.ac_mpc.warm_start import (
    collect_states,
    fit_output_layer,
    param_groups,
    warm_start_params,
)
from lsy_drone_racing.utils import load_config

if TYPE_CHECKING:
    from collections.abc import Callable

    from ml_collections import ConfigDict

    from lsy_drone_racing.control.ac_mpc.model import ModelParams
    from lsy_drone_racing.control.ac_mpc.opponents import Opponent
    from lsy_drone_racing.control.ac_mpc.ppo import TrainState

logger = logging.getLogger(__name__)
REPO = Path(__file__).parents[1]
INIT_LOG_STD = {"mpc": -1.2, "mlp": -0.5}  # Paper, Table II
EVAL_WORLDS = 200
EVAL_SEED_OFFSET = 10_000  # The evaluation's tracks differ from the training's
FIT_STEPS = 100  # Env steps of the trained policy recorded to fit the new output layer
FROZEN_COUNT = 1e12  # Sample count that keeps warm-started observation statistics fixed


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
        "too_close_rate": metrics["too_close"] / n if n else math.nan,
        "mean_gates": metrics["start_gates"] / n_start if n_start else math.nan,
        "finish_rate": finished / n_start if n_start else math.nan,
        "lap_time": metrics["start_finish_steps"] / finished / freq if finished else math.nan,
    }


def imitated_state(
    state: TrainState,
    teacher: dict,
    teacher_model: ModelParams,
    env: TrainEnv,
    actor_mean: Callable,
    ppo: PPO,
    model: ModelParams,
    horizon: int,
    own_width: int,
    mode: imitation.ImitationMode,
    minutes: float,
    seed: int,
) -> TrainState:
    """The training state after the new network has imitated the teacher.

    Args:
        state: Freshly initialized training state.
        teacher: The teacher's checkpoint tree.
        teacher_model: Prediction model of the teacher's MPC.
        env: Training environment, in which the teacher flies.
        actor_mean: `mean(actor_params, obs, mpc_state)` of the new network for one observation.
        ppo: The PPO of the new network (for its optimizer).
        model: Model parameters of the new network (action limits).
        horizon: MPC stages T of teacher and new network.
        own_width: Size of the new network's layer before its MLP.
        mode: "full" or "front".
        minutes: Time budget of the imitation.
        seed: Seed of the action noise and the minibatches.

    Returns:
        The state with the imitated parameters, the teacher's (fixed) observation statistics and
        its reward statistics, if saved.
    """
    obs_stats = RunningStats(
        jnp.asarray(teacher["obs_mean"]), jnp.asarray(teacher["obs_var"]), jnp.asarray(FROZEN_COUNT)
    )
    teacher_params = jax.tree.map(jnp.asarray, teacher["params"])
    teacher_mean = build_actor("mpc", horizon, teacher_model, env.dt)[1]
    record = partial(imitation.record_demonstrations, env, teacher_mean, model)
    key_record, key_fit = jax.random.split(jax.random.key(seed))
    data = jax.jit(record)(teacher_params, obs_stats, key_record)
    params, fitted = imitation.start_params(state.params, teacher_params, mode)
    critic = Critic(own_width)
    params = imitation.fit(params, fitted, actor_mean, critic, data, key_fit, minutes)
    state = state.replace(params=params, opt_state=ppo.tx.init(params), obs_stats=obs_stats)
    if "reward_var" in teacher:
        reward_stats = RunningStats(
            jnp.zeros(1), jnp.asarray(teacher["reward_var"]), jnp.asarray(teacher["reward_count"])
        )
        state = state.replace(reward_stats=reward_stats)
    return state


def make_opponent(
    config: ConfigDict,
    n_envs: int,
    controller: str | None,
    policy: str | None,
    drones: tuple[int, ...],
) -> Opponent | None:
    """The opponent of the given options, or None without one.

    Args:
        config: Race config.
        n_envs: Worlds of the env that the opponent flies in.
        controller: Controller file name in `lsy_drone_racing/control/`, or None.
        policy: Checkpoint directory of a trained policy, or None.
        drones: Indices of the opponent's drones.

    Returns:
        The opponent, or None if neither controller nor policy is given.

    Raises:
        ValueError: If both a controller and a policy are given.
    """
    if controller is not None and policy is not None:
        raise ValueError("Give either an opponent controller or an opponent policy, not both")
    if controller is not None:
        return ControllerOpponent(controller, tuple(drones), config, n_envs)
    if policy is not None:
        return policy_opponent(Path(policy).expanduser(), tuple(drones))
    return None


def main(
    out: str,
    mode: str = "mpc",
    config: str = "real_track.toml",
    hours: float = 5.0,
    n_envs: int = 1000,
    seed: int = 0,
    horizon: int = 2,
    checkpoint_minutes: float = 15.0,
    eval_minutes: float = 5.0,
    device: str = "gpu",
    init_from: str | None = None,
    kept_lr_scale: float = 0.1,
    critic_updates: int = 20,
    freeze_minutes: float = 10.0,
    opponent_controller: str | None = None,
    opponent_policy: str | None = None,
    opponent_drones: tuple[int, ...] = (1,),
    minibatch_size: int = 25_000,
    eval_worlds: int = EVAL_WORLDS,
    own_width: int = 0,
    imitate_from: str | None = None,
    imitate: imitation.ImitationMode = "front",
    imitate_minutes: float = 20.0,
    thrust_cap: float | None = None,
    dynamics: str = SO_RPY,
    clearance_gate: float | None = None,
    clearance_obstacle: float | None = None,
    max_updates: int | None = None,
):
    """Train a policy until the time budget is used up.

    Args:
        out: Output directory for metrics and the checkpoint.
        mode: "mpc" for AC-MPC, "mlp" for AC-MLP.
        config: Race config file name in `config/`.
        hours: Wall-clock budget, including compilation.
        n_envs: Parallel worlds; n_envs * trained drones * 250 must be a multiple of the minibatch
            size. A multi-drone config flies all its drones in every world.
        seed: Seed of the env and the networks.
        horizon: MPC stages T.
        checkpoint_minutes: Interval between checkpoints.
        eval_minutes: Interval between evaluations from the track's start.
        device: "gpu" or "cpu".
        init_from: Checkpoint directory of a trained AC-MPC policy to start from.
        kept_lr_scale: Learning-rate factor of the copied hidden layers with `init_from`.
        critic_updates: Updates that train only the critic with `init_from`.
        freeze_minutes: Minutes in which the copied hidden layers stay fixed with `init_from`.
        opponent_controller: Controller file in `lsy_drone_racing/control/` that flies the
            opponent's drones (multi-drone configs only).
        opponent_policy: Checkpoint directory of a trained policy that flies the opponent's drones.
        opponent_drones: Indices of the drones the opponent flies.
        minibatch_size: PPO minibatch size.
        eval_worlds: Worlds of the evaluation.
        own_width: Size of a ReLU layer between the observation and the MLP of actor and critic
            (AC-MPC only; 0 for none).
        imitate_from: Checkpoint directory of a trained AC-MPC policy (same horizon, no own
            layer) to imitate before PPO.
        imitate: "full" (all layers start random) or "front" (only the layers up to the first
            hidden layer start random, the later ones are copied), see `imitation.py`.
        imitate_minutes: Time budget of the imitation.
        thrust_cap: Fraction of the thrust limit at which the trained drones' thrust is clipped
            (a drone with less maximal thrust); the AC-MPC's MPC also bounds its thrust there.
        dynamics: Prediction model of the MPC, "so_rpy" or "so_rpy_rotor_drag".
        clearance_gate: Smallest allowed clearance to the gates (m); closer counts as a crash.
        clearance_obstacle: Smallest allowed clearance to the poles (m), given with
            `clearance_gate`.
        max_updates: Number of PPO updates of the budget; None for a budget of `hours`.

    Raises:
        ValueError: If a warm start and an imitation are both asked for, the policy to start
            from or imitate does not fit, or only one of the two clearances is given.
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    out_dir = Path(out).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_config(REPO / "config" / config)
    model = load_model_params(cfg.sim.drone, dynamics)
    if (clearance_gate is None) != (clearance_obstacle is None):
        raise ValueError("Give both clearances (gates and poles) or none")
    clearance = None if clearance_gate is None else (clearance_gate, clearance_obstacle)
    freq = race_settings(cfg)[0]
    dt = 1.0 / freq
    ppo_config = PPOConfig(init_log_std=INIT_LOG_STD[mode], minibatch_size=minibatch_size)
    if init_from is not None and imitate_from is not None:
        raise ValueError("Give either a policy to start from or one to imitate, not both")
    if init_from is not None and own_width:
        raise ValueError("A warm start keeps the trained policy's shape: imitate it instead")
    warm = None
    teacher = None
    if imitate_from is not None:
        teacher, teacher_meta = checkpoint.load(Path(imitate_from).expanduser())
        teacher_shape = (
            teacher_meta["mode"],
            teacher_meta["horizon"],
            teacher_meta.get("own_width", 0),
        )
        if teacher_shape != ("mpc", horizon, 0) or mode != "mpc":
            raise ValueError(f"Imitation needs an AC-MPC teacher with horizon {horizon}")
        teacher_model = load_model_params(cfg.sim.drone, teacher_meta.get("dynamics", SO_RPY))
        min_log_std = ppo_config.min_log_std_end
        ppo_config = PPOConfig(
            min_log_std_start=min_log_std,
            min_log_std_end=min_log_std,
            minibatch_size=minibatch_size,
        )
    if init_from is not None:
        warm, warm_meta = checkpoint.load(Path(init_from).expanduser())
        if mode != "mpc" or warm_meta["mode"] != "mpc":
            raise ValueError("Warm starts are implemented for AC-MPC policies only")
        params = warm_start_params(warm["params"], warm_meta["horizon"], horizon)
        min_log_std = ppo_config.min_log_std_end
        ppo_config = PPOConfig(
            min_log_std_start=min_log_std,
            min_log_std_end=min_log_std,
            minibatch_size=minibatch_size,
        )
    opponent = partial(
        make_opponent,
        cfg,
        controller=opponent_controller,
        policy=opponent_policy,
        drones=opponent_drones,
    )
    env = TrainEnv(
        cfg,
        n_envs,
        seed,
        device,
        opponent=opponent(n_envs),
        thrust_cap=thrust_cap,
        mpc_dynamics=dynamics,
        clearance=clearance,
    )
    actor, actor_mean = build_actor(mode, horizon, model, dt, own_width, thrust_cap)
    groups = None
    if warm is not None:
        warm_model = load_model_params(cfg.sim.drone, warm_meta.get("dynamics", SO_RPY))
        old_mean = build_actor(mode, warm_meta["horizon"], warm_model, dt, thrust_cap=thrust_cap)[1]
        obs_stats = RunningStats(
            jnp.asarray(warm["obs_mean"]), jnp.asarray(warm["obs_var"]), jnp.asarray(FROZEN_COUNT)
        )
        collect = partial(
            collect_states,
            env,
            lambda p, o, m: jax.vmap(old_mean, in_axes=(None, 0, 0))(p["actor"], o, m),
            model,
            n_steps=FIT_STEPS,
        )
        data = jax.jit(collect)(warm["params"], obs_stats)
        fit = jax.jit(partial(fit_output_layer, actor_mean))
        params, losses = fit(params, data, jax.random.key(seed))
        logger.info("Output layer fit: loss %.2e -> %.2e", float(losses[0]), float(losses[-1]))
        groups = param_groups(params)
    ppo = PPO(env, actor, actor_mean, model, ppo_config, groups, own_width)
    meta = {
        "mode": mode,
        "horizon": horizon,
        "dt": dt,
        "drone": cfg.sim.drone,
        "config": config,
        "n_envs": n_envs,
        "seed": seed,
        "hours": hours,
        "init_from": init_from,
        "opponent_controller": opponent_controller,
        "opponent_policy": opponent_policy,
        "opponent_drones": list(opponent_drones),
        "own_width": own_width,
        "imitate_from": imitate_from,
        "imitate": imitate if imitate_from is not None else None,
        "thrust_cap": thrust_cap,
        "max_updates": max_updates,
        "dynamics": dynamics,
        "clearance": None
        if clearance is None
        else {"gate": clearance_gate, "obstacle": clearance_obstacle},
    }

    eval_env = TrainEnv(
        cfg,
        eval_worlds,
        seed + EVAL_SEED_OFFSET,
        device,
        track_start_prob=1.0,
        opponent=opponent(eval_worlds),
        thrust_cap=thrust_cap,
        mpc_dynamics=dynamics,
        clearance=clearance,
    )
    evaluate = jax.jit(
        partial(evaluate_from_start, eval_env, lambda p, o, m: ppo.policy(p, o, m)[0], model)
    )

    start = time.monotonic()
    budget = hours * 3600.0
    state = ppo.init(jax.random.key(seed))
    if warm is not None:
        state = state.replace(params=params, opt_state=ppo.tx.init(params), obs_stats=obs_stats)
        if "reward_var" in warm:
            reward_stats = RunningStats(
                jnp.zeros(1), jnp.asarray(warm["reward_var"]), jnp.asarray(warm["reward_count"])
            )
            state = state.replace(reward_stats=reward_stats)
    if teacher is not None:
        state = imitated_state(
            state,
            teacher,
            teacher_model,
            env,
            actor_mean,
            ppo,
            model,
            horizon,
            own_width,
            imitate,
            imitate_minutes,
            seed,
        )
        checkpoint.save(out_dir / "imitated", state.params, state.obs_stats, meta)
        result = evaluate(state.params, state.obs_stats)
        result = {k: float(v) for k, v in jax.device_get(result._asdict()).items()}
        with (out_dir / "eval.jsonl").open("a") as evals:
            evals.write(json.dumps({"iteration": 0, "env_steps": 0} | result) + "\n")
        logger.info(
            "eval imitated  finish %.3f  lap %.2f s  gates %.2f",
            result["finish_rate"],
            result["lap_time"],
            result["mean_gates"],
        )
    last_checkpoint = start
    last_eval = start - 60 * eval_minutes  # Evaluate the starting policy after the first update
    iteration = 0
    best_score = None
    with (out_dir / "metrics.jsonl").open("a") as log, (out_dir / "eval.jsonl").open("a") as evals:
        while (elapsed := time.monotonic() - start) < budget and iteration != max_updates:
            progress = elapsed / budget if max_updates is None else iteration / max_updates
            schedule = schedule_at(progress, ppo_config)
            if warm is not None:
                schedule = schedule._replace(
                    actor_scale=jnp.asarray(float(iteration >= critic_updates)),
                    kept_scale=jnp.asarray(kept_lr_scale if elapsed > 60 * freeze_minutes else 0.0),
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
                "min_log_std": float(schedule.min_log_std),
            }
            row |= episode_summary(metrics, freq) | metrics
            log.write(json.dumps(row) + "\n")
            log.flush()
            logger.info(
                "it %d  steps %.2e  %.0f s  return %.2f  crash %.2f (outside %.2f, close %.2f)  "
                "miss %.2f  "
                "idle %.2f  gates %.2f  finish %.3f  lap %.2f s  log_std %.2f  grad steps %.0f",
                iteration,
                env_steps,
                row["elapsed"],
                row["mean_return"],
                row["crash_rate"],
                row["outside_rate"],
                row["too_close_rate"],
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
            if time.monotonic() - last_eval > 60 * eval_minutes:
                result = evaluate(state.params, state.obs_stats)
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
                    best_meta |= {f"eval_{k}": v for k, v in result.items()}
                    checkpoint.save(
                        out_dir / "best",
                        state.params,
                        state.obs_stats,
                        best_meta,
                        state.reward_stats,
                    )
                last_eval = time.monotonic()
            if time.monotonic() - last_checkpoint > 60 * checkpoint_minutes:
                meta |= {"iteration": iteration, "env_steps": env_steps}
                checkpoint.save(out_dir, state.params, state.obs_stats, meta, state.reward_stats)
                last_checkpoint = time.monotonic()
    meta |= {"iteration": iteration, "env_steps": iteration * ppo_config.n_steps * n_envs}
    checkpoint.save(out_dir, state.params, state.obs_stats, meta, state.reward_stats)
    logger.info("Done after %d updates, checkpoint in %s", iteration, out_dir)


if __name__ == "__main__":
    fire.Fire(main)
