"""Sweep the MPPI iterations and temperature cooling of the tuned spline MPCC++ on seeds.

Every configuration overrides the `[sampling]` parameters `n_iterations`, `cooling`, `nu` and
`target_ess` of `attitude_mppi_mpcc_pp_spline_tuned.py` (see `lsy_drone_racing/control/mpcc/
cooling.py`). Each episode appends one JSON line to the output file; episodes already in it are
skipped, so a run resumes where it stopped, and shards of the task list can run on several PCs.

Run in the `tune` or `tune-gpu` pixi environment:

    $ python results/itac_mppi/sweep.py count
    $ python results/itac_mppi/sweep.py run --out stage1_0.jsonl --seeds "[300,301]" \
        --shard 0 --n_shards 4 --workers 12
    $ python results/itac_mppi/sweep.py run --out stage2.jsonl --configs "J4_itac_nu0.9_ess0.05"
    $ python results/itac_mppi/sweep.py run --out uncapped.jsonl --configs J1_default \
        --controller attitude_mppi_mpcc_pp_spline_uncapped.py --label uncapped
"""

from __future__ import annotations

import json
import logging
import multiprocessing
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import fire

from lsy_drone_racing.tuning.episode import run_episode  # Imports lsy_drone_racing before scipy

logger = logging.getLogger(__name__)

CONFIG = "real_track.toml"
CONTROLLER = "attitude_mppi_mpcc_pp_spline_tuned.py"
ITERATIONS = (2, 4, 8, 16)
NUS = (0.999, 0.99, 0.9, 0.8, 0.6)
TARGET_ESS = (0.25, 0.2, 0.15, 0.1, 0.05, 0.03, 0.01)
STAGE1_SEEDS = tuple(range(300, 320))
# Workers are replaced after this many episodes, see `scripts/tune_mpcc.py`
EPISODES_PER_WORKER = 4


def configurations() -> dict[str, dict]:
    """All configurations of the sweep by name, as overrides of the controller's parameters.

    Returns:
        Overrides by configuration name, e.g. "J4_itac_nu0.9_ess0.05". "J1_ess<x>" is plain MPPI,
        "J1_default" the controller's TOML values without overrides.
    """
    configs = {
        "J1_default": {},
        # 2048 samples, 15 iterations, 1.1 times the tuned target ESS: the sampling of
        # `attitude_mppi_mpcc_pp_spline_uncapped.py`, here with the curvature speed cap
        "J15_n2048_ess1.1x": {
            "n_samples": 2048,
            "n_iterations": 15,
            "cooling": "adaptive",
            "target_ess": 0.021056488693268644,
        },
    }
    for ess in TARGET_ESS:
        configs[f"J1_ess{ess}"] = {"target_ess": ess}
        for n in ITERATIONS:
            for mode in ("adaptive", "fixed_lambda"):
                configs[f"J{n}_{mode}_ess{ess}"] = {
                    "n_iterations": n,
                    "cooling": mode,
                    "target_ess": ess,
                }
            for mode in ("geometric", "itac"):
                for nu in NUS:
                    configs[f"J{n}_{mode}_nu{nu}_ess{ess}"] = {
                        "n_iterations": n,
                        "cooling": mode,
                        "nu": nu,
                        "target_ess": ess,
                    }
    return configs


def safe_episode(name: str, overrides: dict, seed: int, controller: str = CONTROLLER) -> dict:
    """Run one episode and return its record; an exception counts as a failed episode.

    Args:
        name: Configuration name.
        overrides: Controller parameter overrides.
        seed: Seed of the episode.
        controller: Controller file name in `lsy_drone_racing/control/`.

    Returns:
        The JSON record of the episode.
    """
    record = {"config": name, "controller": controller, **overrides, "seed": seed}
    try:
        result = run_episode(CONFIG, controller, seed, overrides)
    except Exception:
        return record | {
            "finished": False,
            "gates_passed": -1,
            "lap_time": None,
            "error": traceback.format_exc(limit=3),
        }
    return record | {
        "finished": result.finished,
        "gates_passed": result.gates_passed,
        "lap_time": result.lap_time,
    }


def done_episodes(path: Path) -> set[tuple[str, int]]:
    """The (configuration, seed) pairs already recorded in a results file."""
    if not path.exists():
        return set()
    with open(path) as f:
        return {(r["config"], r["seed"]) for r in map(json.loads, f) if r}


def count() -> None:
    """Print the number of configurations."""
    print(len(configurations()))


def run(
    out: str,
    seeds: list[int] = STAGE1_SEEDS,
    configs: str | tuple[str, ...] | None = None,
    shard: int = 0,
    n_shards: int = 1,
    workers: int = 8,
    controller: str = CONTROLLER,
    label: str | None = None,
) -> None:
    """Run every (configuration, seed) pair of one shard that is not yet in the output file.

    Args:
        out: Results file (JSON lines), appended to.
        seeds: Seeds of the episodes.
        configs: Comma-separated configuration names to run; None runs all.
        shard: Index of this shard; the task list is split round-robin.
        n_shards: Number of shards.
        workers: Number of worker processes.
        controller: Controller file name in `lsy_drone_racing/control/`.
        label: Name recorded instead of the configuration's name, e.g. to tell another
            controller's runs apart. Needs exactly one configuration.

    Raises:
        ValueError: If a label is given for other than one configuration.
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    all_configs = configurations()
    if configs is not None:
        names = configs.split(",") if isinstance(configs, str) else list(configs)
        all_configs = {name: all_configs[name] for name in names}
    if label is not None:
        if len(all_configs) != 1:
            raise ValueError("A label needs exactly one configuration")
        all_configs = {label: next(iter(all_configs.values()))}
    tasks = [(name, seed) for name in all_configs for seed in seeds][shard::n_shards]
    path = Path(out)
    done = done_episodes(path)
    tasks = [task for task in tasks if task not in done]
    logger.info("%d episodes to run (%d already done)", len(tasks), len(done))

    context = multiprocessing.get_context("spawn")
    with (
        ProcessPoolExecutor(
            max_workers=workers, mp_context=context, max_tasks_per_child=EPISODES_PER_WORKER
        ) as pool,
        open(path, "a") as f,
    ):
        futures = [
            pool.submit(safe_episode, name, all_configs[name], seed, controller)
            for name, seed in tasks
        ]
        for i, future in enumerate(as_completed(futures), 1):
            f.write(json.dumps(future.result()) + "\n")
            f.flush()
            if i % 20 == 0:
                logger.info("%d / %d episodes done", i, len(tasks))


if __name__ == "__main__":
    fire.Fire({"run": run, "count": count})
