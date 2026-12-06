"""Upload stored results of `scripts/bench_mppi.py` to the central W&B project of evaluations.

`bench_mppi.py --upload` uploads right after a run. This script uploads results that were already
run, see `lsy_drone_racing/utils/eval_wandb.py` for how they are stored.

Run as:

    $ python scripts/upload_eval.py benchmarks/mppi/results/real_track_shorter/default.json
    $ python scripts/upload_eval.py benchmarks/mppi/results/real_track_shorter/*.json
    $ python scripts/upload_eval.py <results.json> --commit=abc1234 --branch=dev

Results record the git commit they were run on. Results of older versions of `bench_mppi.py` do
not: their commit has to be given with `--commit` (and `--branch`), otherwise they are uploaded as
the current commit with uncommitted changes, i.e. as new run that never overwrites another.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import fire
from bench_mppi import summarize

from lsy_drone_racing.utils.eval_wandb import ROOT, git_info, upload


def main(*files: str, commit: str | None = None, branch: str | None = None):
    """Upload the results in the given files.

    Args:
        files: Results of `bench_mppi.py`.
        commit: The commit the results were run on, overrides the stored one.
        branch: The branch the results were run on, overrides the stored one.
    """
    if not files:
        raise ValueError("Give at least one results file")
    if commit is not None:  # the full hash, so that the run id is the same as of other uploads
        cmd = ["git", "rev-parse", "--verify", f"{commit}^{{commit}}"]
        commit = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True).stdout
        commit = commit.strip()
    for file in map(Path, files):
        results = json.loads(file.read_text())
        if commit is not None:
            results["git"] = {"branch": branch or "?", "commit": commit, "dirty": False}
        elif "git" not in results:
            print(f"{file} records no commit, uploaded as current commit with uncommitted changes")
            results["git"] = {**git_info(), "dirty": True}
        elif branch is not None:
            results["git"]["branch"] = branch
        results.setdefault("source", "local")
        url = upload(results, summarize(results["variant"], results["records"]))
        print(f"{file}: {url}")


if __name__ == "__main__":
    fire.Fire(main, serialize=lambda _: None)
