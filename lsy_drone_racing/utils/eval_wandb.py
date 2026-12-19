"""Log controller evaluations (results of `scripts/bench_mppi.py`) to one central W&B project.

Evaluations from CI (`benchmarks/mppi/ci_report.py`) and local ones (`bench_mppi.py --upload`,
`scripts/upload_eval.py`) are logged the same way, as one W&B run each, to the project
`eval_project` of `config/data/wandb.toml`:

- config: what was evaluated (race config, variant, MPPI params, controller), on which episodes
  (number of seeds, first and last seed, rngs) and from where (source, branch, commit, dirty, PR)
- summary: the success count and rate, lap times and the counts of the failure causes
- panels: a table of the episodes, a table and bar chart of the outcomes with their mean and median
  times, and a histogram of the lap times
- files: the results with every episode, as `results.json`, for paired comparisons on equal seeds

The run id is derived from the commit, the race config, the variant, its params, the controller and
the episodes. Evaluating the same code on the same episodes again therefore overwrites its run
instead of adding one, so the runs table holds the latest result of every evaluation. Evaluations
with uncommitted changes (`dirty`) always get a new run, as the commit does not describe their code.

`wandb` is imported only inside the functions, so the rest of the package works without it.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import subprocess
import tempfile
import tomllib
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

ROOT = Path(__file__).parents[2]
CONFIG_FILE = ROOT / "config" / "data" / "wandb.toml"
JOB_TYPE = "eval"


def git_info() -> dict[str, Any]:
    """Branch, commit and whether the working tree has uncommitted changes to tracked files."""

    def git(*args: str) -> str:
        out = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False)
        return out.stdout.strip()

    return {
        "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "commit": git("rev-parse", "HEAD"),
        "dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
    }


def episodes(results: dict) -> dict[str, Any]:
    """The episodes an evaluation ran on, from its records."""
    seeds = sorted({r["seed"] for r in results["records"]})
    rngs = sorted({r.get("rng", 0) for r in results["records"]})
    return {
        "n_episodes": len(results["records"]),
        "n_seeds": len(seeds),
        "seed_min": seeds[0] if seeds else None,
        "seed_max": seeds[-1] if seeds else None,
        "rngs": rngs,
    }


def run_id(results: dict) -> str | None:
    """The W&B run id of an evaluation, None (a new run) if it has uncommitted changes."""
    git = results.get("git", {})
    if git.get("dirty", True) or not git.get("commit"):
        return None
    key = {
        "commit": git["commit"],
        "config": results["config"],
        "variant": results["variant"],
        "params": results.get("params", {}),
        "controller": results.get("controller", "attitude_mppi.py"),
        "episodes": sorted((r["seed"], r.get("rng", 0)) for r in results["records"]),
    }
    digest = hashlib.sha1(json.dumps(key, sort_keys=True).encode()).hexdigest()
    return f"eval-{digest[:24]}"


def upload(results: dict, summary: dict) -> str:
    """Log an evaluation to W&B, overwriting the run of the same evaluation if it exists.

    Args:
        results: Results of `bench_mppi.py` with `git` ({branch, commit, dirty}), `source` ("ci" or
            "local") and optionally `pr`.
        summary: Its summary, see `bench_mppi.summarize`.

    Returns:
        The URL of the run, "offline" in offline mode.
    """
    import wandb

    cfg = _load_config()
    git = results.get("git", {})
    branch, commit = git.get("branch") or "?", git.get("commit") or ""
    dirty = bool(git.get("dirty", False))
    stem = Path(results["config"]).with_suffix("").as_posix()  # e.g. scenarios/ci/nominal
    config = {
        "config": results["config"],
        "variant": results["variant"],
        "params": results.get("params", {}),
        "controller": results.get("controller", "attitude_mppi.py"),
        **episodes(results),
        "source": results.get("source", "local"),
        "branch": branch,
        "commit": commit,
        "dirty": dirty,
        "pr": str(results.get("pr", "")),
    }
    # NaN (no finished episode) is stored as null, so the column stays numeric
    keys = ("n", "success", "rate", "time_mean", "time_median", "time_std", "v_max")
    numbers = {k: summary[k] if summary[k] == summary[k] else None for k in keys}
    name = f"{stem}/{results['variant']}@{commit[:7]}{'+dirty' if dirty else ''} n={summary['n']}"
    tags = [t[:64] for t in (config["source"], stem, results["variant"], branch) if t]
    wb = wandb.init(
        entity=cfg["entity"],
        project=cfg.get("eval_project", "evaluation"),
        id=run_id(results),
        resume="allow",
        name=name,
        group=branch,
        job_type=JOB_TYPE,
        tags=tags + (["dirty"] if dirty else []),
        settings=wandb.Settings(silent=True),
    )
    wb.config.update(config, allow_val_change=True)
    wb.summary.update({**numbers, "failures": summary["failures"]})
    wb.log(_panels(results["records"]))
    with tempfile.TemporaryDirectory() as tmp:
        file = Path(tmp) / "results.json"
        file.write_text(json.dumps(results, separators=(",", ":")))
        wb.save(str(file), base_path=tmp, policy="now")
        url = wb.url or "offline"
        wb.finish()
    return url


EPISODE_COLUMNS = ("seed", "rng", "outcome", "gates", "time", "v_max", "v_mean")


def _panels(records: list[dict]) -> dict[str, Any]:
    """Table and charts of the episodes, shown as panels of the run."""
    import wandb

    rows = [[r.get(c) for c in EPISODE_COLUMNS] for r in sorted(records, key=_episode)]
    outcomes = Counter(r["outcome"] for r in records)
    # Successes first, then the failure causes by frequency
    order = sorted(outcomes, key=lambda k: (k != "success", -outcomes[k], k))
    # The time of a success is its lap time, of a failure the time until it failed
    times = {k: [r["time"] for r in records if r["outcome"] == k] for k in order}
    outcome_table = wandb.Table(
        ["outcome", "episodes", "mean time (s)", "median time (s)"],
        [[k, outcomes[k], _round(np.mean(times[k])), _round(np.median(times[k]))] for k in order],
    )
    laps = [[r["time"]] for r in records if r["outcome"] == "success"]
    return {
        "episodes": wandb.Table(list(EPISODE_COLUMNS), rows),
        # Also logs the table, with the mean and median times, as `outcomes_table`
        "outcomes": wandb.plot.bar(outcome_table, "outcome", "episodes", title="Outcomes"),
        "lap_times": wandb.plot.histogram(
            wandb.Table(["lap time (s)"], laps), "lap time (s)", title="Lap times of successes"
        ),
    }


def _round(x: float) -> float:
    return round(float(x), 3)


def _episode(record: dict) -> tuple[int, int]:
    return record["seed"], record.get("rng", 0)


def _load_config() -> dict:
    """The W&B settings, and the API key file for machines shared by several users."""
    if not CONFIG_FILE.exists():
        raise FileNotFoundError(f"{CONFIG_FILE} does not exist, it sets the W&B entity")
    with open(CONFIG_FILE, "rb") as f:
        cfg = tomllib.load(f)
    if not cfg.get("entity"):
        raise ValueError(f"Set entity in {CONFIG_FILE}")
    key_file = ROOT / cfg.get("api_key_file", "secrets/wandb_api_key")
    if not os.environ.get("WANDB_API_KEY") and key_file.exists():
        if key_file.stat().st_mode & 0o077:
            logger.warning(f"{key_file} is readable by other users, restrict it: chmod 600")
        if key := key_file.read_text().strip():
            os.environ["WANDB_API_KEY"] = key
    return cfg
