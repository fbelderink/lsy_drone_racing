"""Markdown table of paired results, with how the failed flights ended (JWS-31).

    python benchmarks/mppi/paired/summary.py <results folder> --names=same,openloop,sub08 \
        --seeds=101-133 [--ref=openloop] [--failures]

One row per variant: finished flights, lap time paired against `ref` (± one standard error, on the
flights both finish), two-gate coverage and median ESS. With `--failures`, one row per failed
flight: gates passed, time, likely cause, nearest gate or obstacle and speed (see `episode.py`).
"""

import glob
import json
from pathlib import Path

import fire
import numpy as np


def load(folder: str, name: str, seeds: list[int]) -> dict[int, dict]:
    """Records of one variant by seed."""
    recs = {}
    for f in glob.glob(str(Path(folder) / f"{name}_*.json")):
        for r in json.loads(Path(f).read_text()):
            if r["seed"] in seeds:
                recs[r["seed"]] = r
    return recs


def main(folder: str, names: str, seeds: str = "101-133", ref: str = "", failures: bool = False):
    """Print the tables."""
    names = names.split(",") if isinstance(names, str) else list(names)
    a, b = (int(x) for x in seeds.split("-"))
    seed_list = list(range(a, b))
    res = {n: load(folder, n, seed_list) for n in names}
    ref = ref or names[0]
    r0 = res[ref] if ref in res else load(folder, ref, seed_list)

    def ok(r: dict) -> bool:
        return r["gates"] == r["n_gates"]

    print(f"| variant | finished | lap vs {ref} (n) | two-gate coverage | ESS median |")
    print("|---|---|---|---|---|")
    for n in names:
        r = res[n]
        both = [s for s in r if ok(r[s]) and s in r0 and ok(r0[s])]
        d = np.array([r[s]["time"] - r0[s]["time"] for s in both])
        se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float("nan")
        cov = [x["two_gate_coverage"] for x in r.values() if x["two_gate_coverage"] is not None]
        ess = np.median([x["ess_median"] for x in r.values()])
        diff = f"{d.mean():+.2f} ± {se:.2f} s ({len(d)})" if len(d) else "–"
        print(
            f"| {n} | {sum(ok(x) for x in r.values())}/{len(r)} | {diff} "
            f"| {np.mean(cov):.3f} | {ess:.0f} |"
        )
    if failures:
        print("\n| variant | seed | gates | time | cause | near | speed |")
        print("|---|---|---|---|---|---|---|")
        for n in names:
            for s, x in sorted(res[n].items()):
                if ok(x):
                    continue
                e = x.get("end") or {}
                near = (
                    f"obstacle {e['obstacle']} ({e['d_obstacle']:.2f} m)"
                    if e.get("cause") == "obstacle"
                    else f"gate {e.get('gate')} ({e.get('d_gate', float('nan')):.2f} m)"
                )
                print(
                    f"| {n} | {s} | {x['gates']} | {x['time']:.2f} | {e.get('cause')} | {near} "
                    f"| {e.get('speed', float('nan')):.1f} |"
                )


if __name__ == "__main__":
    fire.Fire(main)
