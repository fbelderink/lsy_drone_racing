"""Summarise and plot the sample-count sweep of JWS-30 (variants cpu1024, nA<k>, nB<k>, nC<k>).

    python benchmarks/mppi/paired/nsamples.py --seeds=101-133 [--plot=out.png] [--timing=dir]

Prints one row per variant: finish rate, lap time paired against cpu1024 (± one standard error),
two-gate coverage and the reached ESS. With `--timing`, step times are taken from the records in
that folder instead (flown one process at a time, see the card), as those of the parallel sweep are
not comparable.
"""

import glob
import json
import re
from pathlib import Path

import fire
import numpy as np

HERE = Path(__file__).parent
RESULTS = HERE.parents[2] / "benchmarks/mppi/results/paired/real_track"


def _load(folder: Path, name: str, seeds: list[int]) -> dict[int, dict]:
    recs = {}
    for f in glob.glob(str(folder / f"{name}_*.json")):
        for r in json.loads(Path(f).read_text()):
            if r["seed"] in seeds:
                recs[r["seed"]] = r
    return recs


def main(
    seeds: str = "101-133", plot: str | None = None, timing: str | None = None, ref: str = "cpu1024"
):
    """Print the table (markdown) and optionally save the plot."""
    a, b = (int(x) for x in seeds.split("-"))
    seed_list = list(range(a, b))
    names = sorted(
        {re.sub(r"_\d+\.json$", "", Path(f).name) for f in glob.glob(str(RESULTS / "*.json"))}
    )
    names = [n for n in names if re.fullmatch(r"(n[ABC]|f\d+k)\d+", n)]
    names.sort(key=lambda n: (re.sub(r"\d+$", "", n), int(re.search(r"\d+$", n)[0])))
    base = _load(RESULTS, ref, seed_list)
    ok_ref = {s for s, r in base.items() if r["gates"] == r["n_gates"]}
    rows = {}
    print(
        "| variant | n_samples | target ESS | finished | lap time | Δ vs ref ± SE (n) |"
        " two gates in view | reached ESS median [p5, p95] | full step median / p95 |"
        " mppi_step median / p95 |"
        " steps > 20 ms |"
    )
    print("|---" * 11 + "|")
    for n in [ref, *names]:
        r = _load(RESULTS, n, seed_list)
        if not r:
            continue
        ok = [s for s in r if r[s]["gates"] == r[s]["n_gates"]]
        both = [s for s in ok if s in ok_ref]
        d = np.array([r[s]["time"] - base[s]["time"] for s in both])
        se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float("nan")
        cov = np.mean(
            [x["two_gate_coverage"] for x in r.values() if x["two_gate_coverage"] is not None]
        )
        ess = np.median([x["ess_median"] for x in r.values()])
        ess_lo = np.median([x["ess_p05"] for x in r.values()])
        ess_hi = np.median([x["ess_p95"] for x in r.values()])
        t = _load(Path(timing), n, list(range(0, 10**6))) if timing else r
        tv = list(t.values())

        def med(key: str, recs: list[dict] = tv) -> float:
            return float(np.median([x[key] for x in recs]))

        timing_cells = (
            f"{med('ms_median'):.1f} / {med('ms_p95'):.1f} |"
            f" {med('mppi_ms_median'):.1f} / {med('mppi_ms_p95'):.1f} |"
            f" {100 * np.mean([x['over_budget'] for x in tv]):.1f} %"
            if tv
            else "– | – | –"
        )
        x0 = next(iter(r.values()))
        nsamp, tess = x0["n_samples"], x0["target_ess"] * x0["n_samples"]
        mean_t = np.mean([r[s]["time"] for s in ok]) if ok else float("nan")
        print(
            f"| {n} | {nsamp} | {tess:.0f} | {len(ok)}/{len(r)} | {mean_t:.2f} s |"
            f" {d.mean():+.2f} ± {se:.2f} ({len(d)}) | {cov:.3f} |"
            f" {ess:.0f} [{ess_lo:.0f}, {ess_hi:.0f}] | {timing_cells} |"
        )
        rows[n] = dict(
            n=nsamp, frac=round(x0["target_ess"] * 1e4), fin=len(ok) / len(r), d=d.mean(), se=se
        )
        failed = sorted((s, x["gates"]) for s, x in r.items() if s not in ok)
        if failed:
            print(f"<!-- {n} failed (seed, gates): {failed} -->")
    if plot:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
        # Fixed fractions (solid) and fixed effective counts (dashed), each over n_samples
        series = [
            ("target_ess 5 % (A)", "#2a6fdb", "o", "-", lambda k, x: x["frac"] == 500),
            ("target_ess 2.5 %", "#7048e8", "D", "-", lambda k, x: x["frac"] == 250),
            ("target_ess 1.25 %", "#2f9e44", "^", "-", lambda k, x: x["frac"] == 125),
            ("~51 effective (B)", "#d9480f", "s", "--", lambda k, x: k.startswith("nB")),
            ("~205 effective (C)", "#e8590c", "v", ":", lambda k, x: k.startswith("nC")),
        ]
        for label, c, m, ls, pick in series:
            ks = sorted(
                (k for k in rows if k != ref and pick(k, rows[k])), key=lambda k: rows[k]["n"]
            )
            ks = list({rows[k]["n"]: k for k in ks}.values())  # one point per sample count
            if not ks:
                continue
            x = [rows[k]["n"] for k in ks]
            ax1.errorbar(
                x,
                [rows[k]["d"] for k in ks],
                yerr=[rows[k]["se"] for k in ks],
                color=c,
                marker=m,
                ls=ls,
                capsize=3,
                label=label,
            )
            ax2.plot(x, [100 * rows[k]["fin"] for k in ks], color=c, marker=m, ls=ls, label=label)
        ax1.axhline(0, color="gray", lw=0.8, ls="--", label="cpu1024 (reference)")
        ax2.axhline(
            100 * rows[ref]["fin"], color="gray", lw=0.8, ls="--", label="cpu1024 (reference)"
        )
        for ax in (ax1, ax2):
            ax.set_xscale("log", base=2)
            ax.set_xlabel("n_samples")
            ax.grid(alpha=0.3)
        ax1.set_ylabel("lap time vs cpu1024 [s] (paired, ± 1 SE)")
        ax2.set_ylabel("finish rate [%]")
        ax2.legend(fontsize=8)
        fig.suptitle(f"real_track, seeds {a}-{b - 1}, branch defaults (w300p02)")
        fig.tight_layout()
        fig.savefig(plot, dpi=130)


if __name__ == "__main__":
    fire.Fire(main, serialize=lambda _: None)
