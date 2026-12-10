"""Race one controller against sparring opponents, seed by seed, and print head-to-head tables.

    python benchmarks/mppi/head2head/run.py --opponents=pd,rl,mppi --seeds=101-133

`--ego` and `--opponents` are names from `opponents.py`. Every seed is flown twice, with the start
positions swapped (see `race.py`). Races run in parallel processes that share the GPU, so their
step times are only comparable within one run; measure compute with `--workers=1` on an idle
machine. Records go to `benchmarks/mppi/results/head2head/<config stem>/`.

The RL opponent needs PyTorch and wandb (the `rl` extra, e.g. the pixi environment `gpu-tests`).
`--show` prints the tables of stored records without flying.
"""

import json
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import fire
import numpy as np

HERE = Path(__file__).parent
ROOT = HERE.parents[2]


def _list(spec: str | tuple) -> list[str]:
    return spec.split(",") if isinstance(spec, str) else list(spec)


def load(folder: Path, ego: str, opponent: str, seeds: list[int]) -> list[dict]:
    """Records of one pairing, one per seed and start order."""
    records = {}
    for f in folder.glob(f"{ego}_vs_{opponent}_*.json"):
        for r in json.loads(f.read_text()):
            if r["seed"] in seeds:
                records[r["seed"], r["ego_slot"]] = r
    return [records[k] for k in sorted(records)]


def check_starts_swapped(records: list[dict]):
    """Check that the two races of a seed start from the same positions, with the racers swapped."""
    by_key = {(r["seed"], r["ego_slot"]): r for r in records}
    for (seed, slot), a in by_key.items():
        if slot == 0 and (b := by_key.get((seed, 1))):
            assert a["ego"]["start_pos"] == b["opp"]["start_pos"], f"seed {seed}: not swapped"
            assert a["opp"]["start_pos"] == b["ego"]["start_pos"], f"seed {seed}: not swapped"


def mean_se(records: list[dict], value: callable) -> tuple[float, float, int]:
    """Mean of `value` over the races where it is not None, its standard error and their number.

    The two races of a seed share the track, so the error is taken over the seeds' means.
    """
    by_seed = {}
    for r in records:
        if (v := value(r)) is not None:
            by_seed.setdefault(r["seed"], []).append(v)
    values = [v for vs in by_seed.values() for v in vs]
    if not values:
        return float("nan"), float("nan"), 0
    means = np.array([np.mean(vs) for vs in by_seed.values()])
    se = means.std(ddof=1) / np.sqrt(len(means)) if len(means) > 1 else float("nan")
    return float(np.mean(values)), float(se), len(values)


def print_tables(results: dict[str, list[dict]], ego: str):
    """Print the head-to-head table and its details as Markdown."""

    def share(records: list[dict], hit: callable) -> str:
        n = sum(bool(hit(r)) for r in records)
        return f"{n}/{len(records)} ({100 * n / len(records):.0f} %)"

    def lap(records: list[dict], who: str) -> str:
        mean, se, n = mean_se(records, lambda r: r[who]["time"])
        return f"{mean:.2f} ± {se:.2f} s ({n})" if n else "–"

    def table(header: list[str], rows: list[list]):
        print("\n| " + " | ".join(header) + " |")
        print("|" + "---|" * len(header))
        for row in rows:
            print("| " + " | ".join(map(str, row)) + " |")

    results = {k: v for k, v in results.items() if v}
    header = [f"{ego} vs", f"{ego} wins", "opp wins", "no winner", f"{ego} finished"]
    header += ["opp finished", "drone collisions", f"{ego} time ± SE (n)", "opp time ± SE (n)"]
    table(
        header,
        [
            [
                name,
                share(r, lambda x: x["winner"] == "ego"),
                share(r, lambda x: x["winner"] == "opp"),
                share(r, lambda x: x["winner"] not in ("ego", "opp")),
                share(r, lambda x: x["ego"]["finished"]),
                share(r, lambda x: x["opp"]["finished"]),
                share(r, lambda x: x["collision"]),
                lap(r, "ego"),
                lap(r, "opp"),
            ]
            for name, r in results.items()
        ],
    )

    rows = []
    for name, r in results.items():
        for who, label in (("ego", ego), ("opp", name)):
            causes = Counter(x[who]["cause"] for x in r if not x[who]["finished"])
            rows.append(
                [
                    f"{ego} vs {name}",
                    f"{label} ({who})",
                    f"{np.mean([x[who]['gates'] for x in r]):.1f}",
                    ", ".join(f"{c} {n}" for c, n in causes.most_common()) or "–",
                    f"{np.median([x[who]['ms_median'] for x in r]):.1f}",
                    f"{np.median([x[who]['ms_p95'] for x in r]):.1f}",
                ]
            )
    table(["pairing", "drone", "mean gates", "did not finish", "step ms", "step ms p95"], rows)

    rows = []
    for name, r in results.items():
        times = [x["collision_time"] for x in r if x["collision"]]
        first = Counter(g for x in r for g in x["gate_first"])
        n_first = sum(first.values())
        rows.append(
            [
                name,
                f"{np.median(times):.1f} s" if times else "–",
                sum(t < 2.0 for t in times),
                f"{np.median([x['min_distance'] for x in r]):.2f} m",
                f"{sum(x['ego']['overtakes'] for x in r)} / "
                f"{sum(x['opp']['overtakes'] for x in r)}",
                f"{100 * first['ego'] / n_first:.0f} %" if n_first else "–",
            ]
        )
    header = [f"{ego} vs", "collision time (median)", "collisions in first 2 s"]
    header += ["min distance (median)", f"overtakes by {ego} / opp", f"gates {ego} passed first"]
    table(header, rows)

    rows = []
    for name, r in results.items():
        for slot in (0, 1):
            s = [x for x in r if x["ego_slot"] == slot]
            if s:
                rows.append(
                    [
                        name,
                        slot,
                        share(s, lambda x: x["winner"] == "ego"),
                        share(s, lambda x: x["winner"] == "opp"),
                        share(s, lambda x: x["collision"]),
                    ]
                )
    table([f"{ego} vs", f"{ego} start slot", f"{ego} wins", "opp wins", "drone collisions"], rows)


def main(
    ego: str = "mppi",
    opponents: str = "pd,rl,mppi",
    seeds: str = "101-133",
    config: str = "real_track.toml",
    workers: int = 4,
    batch: int = 2,
    max_time: float = 75.0,
    results: str | None = None,
    show: bool = False,
):
    """Race `ego` against every opponent on every seed (half-open range "a-b"), both start orders.

    Args:
        ego: Controller under test, a name from `opponents.py`.
        opponents: Comma-separated names from `opponents.py`.
        seeds: Half-open seed range, e.g. "101-133" for seeds 101 to 132.
        config: Race config in `config/`. With one start position, a second is added beside it.
        workers: Number of parallel processes.
        batch: Seeds per process; a process's memory grows with every race.
        max_time: Race time limit in seconds. The slower opponents need about 55 s.
        results: Folder for the records instead of the default.
        show: Only print the tables of the stored records.
    """
    names = _list(opponents)
    a, b = (int(x) for x in str(seeds).split("-"))
    seed_list = list(range(a, b))
    default = ROOT / "benchmarks/mppi/results/head2head" / Path(config).stem
    out = Path(results) if results else default
    out.mkdir(parents=True, exist_ok=True)
    jobs = []
    if not show:
        for name in names:
            for f in out.glob(f"{ego}_vs_{name}_*.json"):
                if {r["seed"] for r in json.loads(f.read_text())} & set(seed_list):
                    f.unlink()  # never mix the records of an earlier run into this one
            jobs += [(name, seed_list[i : i + batch]) for i in range(0, len(seed_list), batch)]
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(filter(None, [str(ROOT), os.environ.get("PYTHONPATH")])),
        "SCIPY_ARRAY_API": "1",
        # Several processes share the GPU; JAX would otherwise reserve most of it in the first
        "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
    }
    running = []
    while jobs or running:
        running = [p for p in running if p.poll() is None]
        while jobs and len(running) < workers:
            name, ss = jobs.pop(0)
            stem = out / f"{ego}_vs_{name}_{ss[0]}"
            cmd = [sys.executable, str(HERE / "race.py"), config, ego, name]
            cmd += [",".join(map(str, ss)), f"{stem}.json", str(max_time)]
            with open(f"{stem}.log", "w") as log:
                running.append(subprocess.Popen(cmd, env=env, stdout=log, stderr=log))
        time.sleep(0.5)

    res = {name: load(out, ego, name, seed_list) for name in names}
    for name, records in res.items():
        check_starts_swapped(records)
        if len(records) < 2 * len(seed_list):
            print(f"WARNING: {name}: {len(records)}/{2 * len(seed_list)} races, see {out}/*.log")
    print_tables(res, ego)


if __name__ == "__main__":
    fire.Fire(main, serialize=lambda _: None)
