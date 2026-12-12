"""Tune an MPCC controller with TuRBO-1 on seeded episodes.

`--controller` selects the search space (`lsy_drone_racing/tuning/search_space.py`): "pp" for
MPCC++ (`attitude_mppi_mpcc_pp.py`), "pmm" for the PMM MPCC (`attitude_mppi_mpcc_pmm.py`). Every
candidate runs on the same seeds in parallel worker processes; its reward combines the share of
finished episodes and their mean lap time (see `lsy_drone_racing/tuning/reward.py`). Results are
appended to `<out>/results.jsonl` after every round, from which `--resume` continues. A tuned
candidate is installed by writing its parameters into the controller's TOML file in
`config/controllers/`.

Run in the `tune` pixi environment:

    $ python scripts/tune_mpcc.py tune --out tuning_runs/first --workers 20
    $ python scripts/tune_mpcc.py tune --out tuning_runs/first --resume
    $ python scripts/tune_mpcc.py check --out tuning_runs/first --top 5
    $ python scripts/tune_mpcc.py tune --controller pmm --config real_track.toml --out ...

`tune-alternating` tunes a space with blocks (e.g. "pp_spline_retune") one block at a time, in
timed phases, with one model of all evaluations:

    $ python scripts/tune_mpcc.py tune-alternating --controller pp_spline_retune \
        --config real_track.toml --out tuning_runs/retune --minutes "[60,30]" --cycles 7
"""

from __future__ import annotations

import json
import logging
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import fire
import numpy as np
import torch

from lsy_drone_racing.tuning.episode import run_episode
from lsy_drone_racing.tuning.reward import EpisodeResult, reward
from lsy_drone_racing.tuning.schedule import alternating_phases, next_phase
from lsy_drone_racing.tuning.search_space import SEARCH_SPACES
from lsy_drone_racing.tuning.turbo import (
    Evaluation,
    TurboState,
    continue_state,
    next_batch,
    next_block_batch,
    update_state,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from lsy_drone_racing.tuning.search_space import SearchSpace

logger = logging.getLogger(__name__)

# The first nine seeds finish with the untuned controller, seed 29 hits a pole
TUNING_SEEDS = (0, 1, 2, 3, 4, 5, 6, 7, 8, 29)
CHECK_SEEDS = tuple(range(40, 60))
# Workers are replaced after this many episodes: even with `jax.clear_caches` after each episode,
# a worker's memory grows by a few hundred MB per episode
EPISODES_PER_WORKER = 4


def evaluate(
    pool: ProcessPoolExecutor,
    controller: str,
    config: str,
    seeds: Sequence[int],
    candidates: list[dict],
) -> list[list[EpisodeResult]]:
    """Run every candidate on every seed in parallel.

    Args:
        pool: Worker processes.
        controller: Controller file name in `lsy_drone_racing/control/`.
        config: Config file name in `config/`.
        seeds: Seeds of the episodes.
        candidates: Controller overrides of every candidate.

    Returns:
        The episode results of every candidate, in the order of seeds.
    """
    futures = [
        [pool.submit(run_episode, config, controller, seed, overrides) for seed in seeds]
        for overrides in candidates
    ]
    return [[future.result() for future in candidate] for candidate in futures]


def summary(results: Sequence[EpisodeResult]) -> str:
    """Share of finished episodes and their mean lap time, e.g. "9/10 finished, 7.32 s"."""
    lap_times = [result.lap_time for result in results if result.finished]
    mean_lap_time = f"{np.mean(lap_times):.2f} s" if lap_times else "-"
    return f"{len(lap_times)}/{len(results)} finished, {mean_lap_time}"


def read_records(path: Path) -> list[dict]:
    """Read the records of `results.jsonl`, one per evaluated candidate."""
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def to_evaluation(record: dict) -> Evaluation:
    """The part of a record that TuRBO needs."""
    state = None if record["state"] is None else TurboState(**record["state"])
    return Evaluation(record["run"], tuple(record["x"]), record["reward"], state)


def search_space(controller: str, start: str | None) -> SearchSpace:
    """The search space of a controller, starting from another parameter file if given.

    Args:
        controller: A key of `SEARCH_SPACES`.
        start: Parameter file to start from, see `SearchSpace.with_start`; None for the defaults.

    Returns:
        The search space.

    Raises:
        ValueError: If a start file is given for a space that does not support one.
    """
    space = SEARCH_SPACES[controller]
    if start is None:
        return space
    if space.with_start is None:
        raise ValueError(f"The search space {controller} cannot start from another file")
    return space.with_start(Path(start))


def warm_start_record(record: dict, source: str, space: SearchSpace) -> dict:
    """Place a record of another search, possibly over fewer variables, into this search space.

    Variables that the other search did not tune had the controller's defaults, so they get those.
    Its trust region continues with this search's dimension.

    Args:
        record: Record of the other search's `results.jsonl`.
        source: Path of that file, stored in the record.
        space: This search's space.

    Returns:
        The record in this search space.
    """
    values = space.default_values() | record["values"]
    state = record["state"]
    if state is not None:
        state = state | {"dim": space.dim}
    x = space.values_to_unit(values).tolist()
    return record | {"x": x, "values": values, "state": state, "warm_start": source}


def tune(
    out: str | None = None,
    controller: str = "pp",
    config: str = "level2.toml",
    seeds: Sequence[int] = TUNING_SEEDS,
    n_candidates: int = 200,
    batch: int = 2,
    n_init: int = 20,
    turbo_length: float = TurboState.length,
    turbo_length_min: float = TurboState.length_min,
    workers: int = 20,
    resume: bool = False,
    warm_start: str | None = None,
    design_seed: int = 0,
    start: str | None = None,
):
    """Search the parameters with TuRBO-1.

    A warm start copies the evaluations of another search into this one and continues it: its
    initial design and trust region carry over, and its evaluations count towards n_candidates.

    Args:
        out: Output directory, `tuning_runs/<timestamp>` if None.
        controller: Search space, a key of `SEARCH_SPACES`.
        config: Config file name in `config/`.
        seeds: Seeds of every candidate's episodes.
        n_candidates: Total number of candidates, including those of earlier sessions.
        batch: Candidates per round.
        n_init: Size of the initial design of every run of TuRBO-1. The first one starts with the
            controller's defaults.
        turbo_length: Side length of every run's first trust region in the unit cube; 1.6 covers
            the whole cube.
        turbo_length_min: Side length below which a run restarts with a new initial design.
        workers: Number of parallel episodes.
        resume: Continue from `<out>/results.jsonl`.
        warm_start: `results.jsonl` of another search to start from, for a new search only.
        design_seed: Offset of the initial designs' seeds, see `next_batch`. Parallel searches with
            the same settings need different ones. Keep it when resuming.
        start: Parameter file whose values the search starts from instead of the controller's
            defaults, see `SearchSpace.with_start`. Keep it when resuming and for `check`.
    """
    space = search_space(controller, start)
    out_dir = Path(out or f"tuning_runs/{datetime.now():%Y%m%d_%H%M%S}")
    log_path = out_dir / "results.jsonl"
    if resume:
        records = read_records(log_path)
        assert all(record["seeds"] == list(seeds) for record in records), "Seeds changed"
    else:
        assert not log_path.exists(), f"{log_path} exists, pass --resume to continue"
        out_dir.mkdir(parents=True, exist_ok=True)
        records = []
        if warm_start is not None:
            records = [
                warm_start_record(r, warm_start, space) for r in read_records(Path(warm_start))
            ]
            assert all(record["seeds"] == list(seeds) for record in records), "Seeds differ"
            with open(log_path, "w") as f:
                f.writelines(json.dumps(record) + "\n" for record in records)
            logger.info(f"Warm start from {len(records)} evaluations of {warm_start}")
    history = [to_evaluation(record) for record in records]
    x_default = torch.tensor(space.values_to_unit(space.default_values()), dtype=torch.float64)

    # Spawned workers: forked ones would inherit the parent's JAX and torch thread pools
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=context, max_tasks_per_child=EPISODES_PER_WORKER
    ) as pool:
        while len(history) < n_candidates:
            t_start = time.perf_counter()
            X_next, run, state = next_batch(
                history,
                space.dim,
                n_init,
                batch,
                x_default,
                turbo_length,
                turbo_length_min,
                design_seed,
            )
            X_next = X_next[: n_candidates - len(history)]
            values = [space.unit_to_values(x.numpy()) for x in X_next]
            overrides = [space.to_overrides(v) for v in values]
            results = evaluate(pool, space.controller, config, seeds, overrides)
            rewards = [reward(candidate) for candidate in results]
            if state is not None:
                state = update_state(state, rewards)

            with open(log_path, "a") as f:
                for x, value, candidate, candidate_reward in zip(
                    X_next, values, results, rewards, strict=True
                ):
                    record = {
                        "run": run,
                        "x": x.tolist(),
                        "values": value,
                        "reward": candidate_reward,
                        "seeds": list(seeds),
                        "results": [asdict(result) for result in candidate],
                        "state": None if state is None else asdict(state),
                    }
                    f.write(json.dumps(record) + "\n")
                    history.append(to_evaluation(record))

            best = max(history, key=lambda evaluation: evaluation.reward)
            round_summary = "; ".join(
                f"{r:.2f} ({summary(c)})" for r, c in zip(rewards, results, strict=True)
            )
            length = "design" if state is None else f"length {state.length:.3f}"
            logger.info(
                f"{len(history)}/{n_candidates} run {run} {length}: {round_summary}. "
                f"Best {best.reward:.2f}. {time.perf_counter() - t_start:.0f} s"
            )


def tune_alternating(
    out: str,
    controller: str = "pp_spline_retune",
    config: str = "real_track.toml",
    seeds: Sequence[int] = TUNING_SEEDS,
    blocks: Sequence[str] = ("cost", "sampling"),
    minutes: Sequence[float] = (60.0, 30.0),
    cycles: int = 7,
    batch: int = 2,
    n_init: int = 9,
    turbo_length: float = TurboState.length_max,
    turbo_length_min: float = TurboState.length_min,
    workers: int = 18,
    resume: bool = False,
    design_seed: int = 0,
):
    """Search the parameters with TuRBO, one block of them at a time, in timed phases.

    The phases go through the blocks in turn, cycles times. Every phase changes only its block,
    around the best candidate so far, and starts a new trust region of side length turbo_length.
    The model is fit on all evaluations of all phases. The first phase starts with an initial
    design of its block around the controller's defaults.

    Args:
        out: Output directory.
        controller: Search space with blocks, a key of `SEARCH_SPACES`.
        config: Config file name in `config/`.
        seeds: Seeds of every candidate's episodes.
        blocks: Names of the blocks in the order of one cycle, see `SearchSpace.blocks`.
        minutes: Time of each block's phase in minutes, in the order of blocks.
        cycles: Number of cycles.
        batch: Candidates per round.
        n_init: Size of the initial design, including the defaults.
        turbo_length: Side length of every phase's first trust region; 1.6 covers the whole cube.
        turbo_length_min: Side length at which a trust region stops shrinking.
        workers: Number of parallel episodes.
        resume: Continue from `<out>/results.jsonl`.
        design_seed: Seed of the initial design. Keep it when resuming.
    """
    space = SEARCH_SPACES[controller]
    phases = alternating_phases(blocks, minutes, cycles)
    for phase in phases:
        space.block_indices(phase.block)  # Raises for an unknown block
    out_dir = Path(out)
    log_path = out_dir / "results.jsonl"
    if resume:
        records = read_records(log_path)
        assert all(record["seeds"] == list(seeds) for record in records), "Seeds changed"
    else:
        assert not log_path.exists(), f"{log_path} exists, pass --resume to continue"
        out_dir.mkdir(parents=True, exist_ok=True)
        records = []
    x_default = torch.tensor(space.values_to_unit(space.default_values()), dtype=torch.float64)

    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=context, max_tasks_per_child=EPISODES_PER_WORKER
    ) as pool:
        while True:
            phase = next_phase([(r["phase"], r["seconds"]) for r in records], phases)
            if phase == len(phases):
                break
            t_start = time.perf_counter()
            block = phases[phase].block
            phase_records = [r for r in records if r["phase"] == phase]
            state = to_evaluation(phase_records[-1]).state if phase_records else None
            X_next, state = next_block_batch(
                [to_evaluation(record) for record in records],
                space.block_indices(block),
                state,
                n_init,
                batch,
                x_default,
                turbo_length,
                turbo_length_min,
                design_seed,
            )
            values = [space.unit_to_values(x.numpy()) for x in X_next]
            overrides = [space.to_overrides(v) for v in values]
            results = evaluate(pool, space.controller, config, seeds, overrides)
            rewards = [reward(candidate) for candidate in results]
            if state is not None:
                state = continue_state(state, rewards)
            seconds = (time.perf_counter() - t_start) / len(X_next)

            with open(log_path, "a") as f:
                for x, value, candidate, candidate_reward in zip(
                    X_next, values, results, rewards, strict=True
                ):
                    record = {
                        "run": 0,
                        "phase": phase,
                        "block": block,
                        "seconds": seconds,
                        "x": x.tolist(),
                        "values": value,
                        "reward": candidate_reward,
                        "seeds": list(seeds),
                        "results": [asdict(result) for result in candidate],
                        "state": None if state is None else asdict(state),
                    }
                    f.write(json.dumps(record) + "\n")
                    records.append(record)

            best = max(records, key=lambda record: record["reward"])
            round_summary = "; ".join(
                f"{r:.2f} ({summary(c)})" for r, c in zip(rewards, results, strict=True)
            )
            length = "design" if state is None else f"length {state.length:.3f}"
            logger.info(
                f"{len(records)} phase {phase + 1}/{len(phases)} {block} {length}: "
                f"{round_summary}. Best {best['reward']:.2f}. {seconds * len(X_next):.0f} s"
            )


def check(
    out: str,
    controller: str = "pp",
    config: str = "level2.toml",
    seeds: Sequence[int] = CHECK_SEEDS,
    top: int = 5,
    workers: int = 20,
    start: str | None = None,
):
    """Run the best candidates and the controller's defaults on seeds not used for tuning.

    Prints the results and writes them to `<out>/check.jsonl`.

    Args:
        out: Output directory of `tune`.
        controller: Search space, a key of `SEARCH_SPACES`.
        config: Config file name in `config/`.
        seeds: Seeds of the episodes.
        top: Number of best candidates to check.
        workers: Number of parallel episodes.
        start: The `start` of the search, whose values are then the defaults.
    """
    space = search_space(controller, start)
    out_dir = Path(out)
    records = sorted(read_records(out_dir / "results.jsonl"), key=lambda r: -r["reward"])
    candidates = [("defaults", space.default_values())]
    # Variables that the search did not tune had the controller's defaults
    candidates += [
        (f"tuned #{rank + 1}", space.default_values() | r["values"])
        for rank, r in enumerate(records[:top])
    ]

    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=context, max_tasks_per_child=EPISODES_PER_WORKER
    ) as pool:
        overrides = [space.to_overrides(values) for _, values in candidates]
        results = evaluate(pool, space.controller, config, seeds, overrides)

    with open(out_dir / "check.jsonl", "w") as f:
        for (name, values), candidate in zip(candidates, results, strict=True):
            record = {
                "name": name,
                "values": values,
                "reward": reward(candidate),
                "seeds": list(seeds),
                "results": [asdict(result) for result in candidate],
            }
            f.write(json.dumps(record) + "\n")
            logger.info(f"{name}: reward {reward(candidate):.2f}, {summary(candidate)}")
            logger.info("    " + ", ".join(f"{k}={v:.4g}" for k, v in values.items()))


if __name__ == "__main__":
    logging.basicConfig(format="%(asctime)s %(message)s")
    logger.setLevel(logging.INFO)
    fire.Fire({"tune": tune, "tune-alternating": tune_alternating, "check": check})
