"""Compare MPPI variants seed by seed on one config, many single-threaded episodes in parallel.

    python benchmarks/mppi/paired/run.py --variants=dev,long_T3 --seeds=101-133 \
        --config=real_track.toml --dev_tree=/tmp/maadr_dev

Variants are defined in `variants.py`. A variant with `"tree": "dev"` is flown from `--dev_tree`,
e.g. `git worktree add /tmp/maadr_dev origin/dev`; all others from this checkout. The first
variant is the reference of the paired comparison. Each worker runs one CPU thread, so the step
times in the table are only comparable within one run; measure compute separately on an idle
machine with all threads. Results go to `benchmarks/mppi/results/paired/<config stem>/`.
"""

import glob
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import fire
import numpy as np

HERE = Path(__file__).parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
from variants import VARIANTS  # noqa: E402


def _seeds(spec: str) -> list[int]:
    a, b = (int(x) for x in str(spec).split("-"))
    return list(range(a, b))


def main(
    variants: str = "dev,long_T3",
    seeds: str = "101-133",
    config: str = "real_track.toml",
    dev_tree: str | None = None,
    workers: int = 9,
    batch: int = 4,
    extra_pythonpath: str = "",
    results: str | None = None,
):
    """Run every variant on every seed (half-open range "a-b") and print a paired summary.

    Args:
        variants: Comma-separated names from `variants.py`; the first one is the reference.
        seeds: Half-open seed range, e.g. "101-133" for seeds 101 to 132.
        config: Race config in `config/`.
        dev_tree: Checkout that variants with `"tree": "dev"` are flown from.
        workers: Number of parallel single-threaded processes.
        batch: Seeds per process (each process compiles the controller once per seed).
        extra_pythonpath: Appended to PYTHONPATH, e.g. a folder with missing packages.
        results: Folder for the records instead of the default, e.g. for a timing run.
    """
    names = variants.split(",") if isinstance(variants, str) else list(variants)
    seed_list = _seeds(seeds)
    out = Path(results) if results else ROOT / "benchmarks/mppi/results/paired" / Path(config).stem
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(n, seed_list[i : i + batch]) for i in range(0, len(seed_list), batch) for n in names]
    env_base = {
        **os.environ,
        "SCIPY_ARRAY_API": "1",
        "XLA_FLAGS": "--xla_cpu_multi_thread_eigen=false",
        "OMP_NUM_THREADS": "1",
        # Several processes share the GPU; JAX would otherwise reserve most of it in the first
        "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
    }
    running = []
    while jobs or running:
        running = [p for p in running if p.poll() is None]
        while jobs and len(running) < workers:
            name, ss = jobs.pop(0)
            v = VARIANTS[name]
            tree = str(Path(dev_tree).resolve()) if v.get("tree") == "dev" else str(ROOT)
            path = ":".join(p for p in (tree, extra_pythonpath) if p)
            env = {**env_base, "PYTHONPATH": path, "PARAMS": json.dumps(v.get("params", {}))}
            env |= v.get("env", {})  # e.g. JAX_PLATFORMS=cpu to fly a variant on the CPU
            f = out / f"{name}_{ss[0]}.json"
            cmd = [sys.executable, str(HERE / "episode.py"), tree, config, ",".join(map(str, ss))]
            log = open(out / f"{name}_{ss[0]}.err", "w")  # noqa: SIM115
            running.append(subprocess.Popen([*cmd, str(f)], env=env, stderr=log))
        time.sleep(0.5)

    res = {}
    for n in names:
        recs = {}
        for f in glob.glob(str(out / f"{n}_*.json")):
            for r in json.loads(Path(f).read_text()):
                if r["seed"] in seed_list:
                    recs[r["seed"]] = r
        res[n] = recs
    ref = res[names[0]]
    for n in names:
        r = res[n]
        ok = [s for s in r if r[s]["gates"] == r[s]["n_gates"]]
        both = [s for s in ok if s in ref and ref[s]["gates"] == ref[s]["n_gates"]]
        d = np.array([r[s]["time"] - ref[s]["time"] for s in both])
        se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float("nan")
        cov = [x["two_gate_coverage"] for x in r.values() if x["two_gate_coverage"] is not None]
        mean_time = np.mean([r[s]["time"] for s in ok]) if ok else float("nan")
        cov_mean, cov_min = (np.mean(cov), min(cov)) if cov else (0.0, 0.0)
        failed = sorted((s, x["gates"]) for s, x in r.items() if s not in ok)
        print(
            f"{n:<16} finished {len(ok)}/{len(r)}  mean time {mean_time:.2f}s"
            f"  vs {names[0]} {d.mean():+.2f}s ±{se:.2f} (n={len(d)})"
            f"  two-gate coverage mean {cov_mean:.3f} min {cov_min:.3f}"
            f"  failed (seed, gates) {failed}"
        )


if __name__ == "__main__":
    fire.Fire(main, serialize=lambda _: None)
