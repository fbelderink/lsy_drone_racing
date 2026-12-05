"""Report of an evaluation in CI, see `.github/workflows/evaluation.yml`.

Takes the results of `scripts/bench_mppi.py` for the evaluated commit and, optionally, those of the
branch it is compared with (the target of a pull request) as baseline, and writes to `out_dir`:

- `results.json`: the benchmark results with the commit, branch and PR they belong to. CI stores it
  as artifact, from which later runs on pull requests take their target branch's baseline.
- `report.md`: the summary table and the paired comparison with the baseline, for the PR comment
  and the job summary.
- `summary.json`: the key numbers, and whether the success count dropped by more than `max_drop`.

If `WANDB_API_KEY` is set and `config/data/wandb.toml` exists, the evaluation is also logged as a
W&B run (project `eval_project` in that file), grouped by branch, so that the latest results of
every branch are in one table.

Run as:

    $ python benchmarks/mppi/ci_report.py benchmarks/mppi/results/real_track_shorter/default.json \
        --baseline baseline/results.json --out_dir evaluation --branch my-branch --commit abc123
"""

from __future__ import annotations

import json
import os
import sys
import tomllib
from pathlib import Path

import fire

ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from bench_mppi import paired, summarize  # noqa: E402

TIMES = ("time_mean", "time_median")  # NaN if no episode finished


def main(
    results: str,
    out_dir: str = "evaluation",
    baseline: str | None = None,
    branch: str = "",
    commit: str = "",
    pr: str | int = "",
    max_drop: str | int | None = None,
):
    """Write the report of an evaluation and log it to W&B.

    Args:
        results: Results of `bench_mppi.py` for the evaluated commit.
        out_dir: Directory for `results.json`, `report.md` and `summary.json`.
        baseline: `results.json` of an earlier report, usually of the pull request's target branch.
            Skipped if it does not exist.
        branch: Name of the evaluated branch.
        commit: The evaluated commit.
        pr: Number of the pull request, if any.
        max_drop: Largest tolerated drop of the success count against the baseline. Empty or
            None never reports a regression.
    """
    run = json.loads(Path(results).read_text())
    run["ci"] = {"branch": branch, "commit": commit, "pr": str(pr)}
    base = None
    if baseline is not None and Path(baseline).exists():
        base = json.loads(Path(baseline).read_text())

    s = summarize(_label(run), run["records"])
    b = summarize(_label(base), base["records"]) if base is not None else None
    drop = b["success"] - s["success"] if b is not None else 0
    regression = max_drop not in (None, "") and b is not None and drop > int(max_drop)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(run, separators=(",", ":")))
    (out / "report.md").write_text(_report(run, s, base, b, regression, max_drop))
    # NaN is not valid JSON, it is stored as null
    summary = {
        **{k: s[k] if s[k] == s[k] else None for k in ("n", "success", "rate", *TIMES)},
        "failures": s["failures"],
        "baseline_success": b["success"] if b is not None else None,
        "baseline_n": b["n"] if b is not None else None,
        "regression": bool(regression),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print((out / "report.md").read_text())

    if os.environ.get("WANDB_API_KEY"):
        _log_wandb(run, summary, out / "results.json")


def _label(results: dict) -> str:
    ci = results.get("ci", {})
    commit = ci.get("commit", "")[:7]
    return f"{ci.get('branch') or '?'} ({commit})" if commit else ci.get("branch") or "?"


def _row(s: dict) -> str:
    fails = ", ".join(f"{k} {v}" for k, v in sorted(s["failures"].items())) or "-"
    return (
        f"| {s['name']} | {s['success']}/{s['n']} | {s['rate']:.1%} | {s['time_mean']:.3f} | "
        f"{s['time_median']:.3f} | {fails} |"
    )


def _report(
    run: dict,
    s: dict,
    base: dict | None,
    b: dict | None,
    regression: bool,
    max_drop: str | int | None,
) -> str:
    lines = [
        f"### Evaluation: {run['config']}, {s['n']} episodes",
        "",
        "| | success | rate | lap mean (s) | lap median (s) | failures |",
        "|---|---|---|---|---|---|",
        _row(s),
    ]
    if b is not None:
        paired_text = paired(base["records"], run["records"])
        lines += [_row(b), "", f"**Paired vs {_label(base)}:** {paired_text}"]
    else:
        lines += ["", "No baseline yet: the first evaluation of the target branch creates it."]
    # Standard deviation of a success count with the observed rate, from episode to episode
    sd = (s["n"] * s["rate"] * (1 - s["rate"])) ** 0.5
    lines += [
        "",
        f"Noise: a success count of {s['n']} episodes varies by about ±{sd:.1f} (1σ, binomial). "
        "Lap times are of the episodes that finished.",
    ]
    if regression:
        drop = b["success"] - s["success"]
        lines += [
            "",
            f"**Regression:** {drop} successes fewer than the baseline (tolerated: {max_drop}).",
        ]
    lines += ["", f"Failed episodes (seed, rng, cause, gates): {s['failed_seeds']}"]
    return "\n".join(lines) + "\n"


def _log_wandb(run: dict, summary: dict, results_file: Path):
    settings = ROOT / "config" / "data" / "wandb.toml"
    if not settings.exists():
        print(f"{settings} does not exist, not logging to W&B")
        return
    import wandb

    with open(settings, "rb") as f:
        cfg = tomllib.load(f)
    ci = run["ci"]
    wb = wandb.init(
        entity=cfg["entity"],
        project=cfg.get("eval_project", "evaluation"),
        name=f"{ci['branch']}@{ci['commit'][:7]}",
        group=ci["branch"],
        job_type="eval",
        tags=[t for t in (ci["branch"][:64], Path(run["config"]).stem) if t],
        config={**ci, "config": run["config"], "variant": run["variant"], "params": run["params"]},
        settings=wandb.Settings(silent=True),
    )
    wb.summary.update(summary)
    wb.save(str(results_file), base_path=str(results_file.parent), policy="now")
    wb.finish()


if __name__ == "__main__":
    fire.Fire(main, serialize=lambda _: None)
