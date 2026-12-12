"""Plot the results of `sweep.py`: finish rate and lap time per configuration.

Reads `data/stage1_*.jsonl` and `data/stage2*.jsonl` next to this file, writes PNGs to `figures/`
and prints the stage tables in Markdown:

    $ python results/itac_mppi/plot.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

HERE = Path(__file__).parent
PLOTS = HERE / "figures"
ITERATIONS = (1, 2, 4, 8, 16)
NUS = (0.999, 0.99, 0.9, 0.8, 0.6)
MODES = ("adaptive", "fixed_lambda", "geometric", "itac")
# Categorical slots in fixed order: one per nu, and one per cooling mode
SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac")
MARKERS = ("o", "s", "^", "D", "v")
BASELINE = "#7a7a7a"
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "blue", ["#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
)
SEQUENTIAL_R = SEQUENTIAL.reversed()
MODE_COLORS = {"none": BASELINE} | dict(zip(MODES, SERIES))
MODE_LABELS = {
    "none": "1 iteration",
    "adaptive": "adaptive λ, no cooling",
    "fixed_lambda": "fixed λ, no cooling",
    "geometric": "geometric cooling (ν²)",
    "itac": "ITAC cooling",
}
# Iteration counts as sequential blue steps, lightest for 2
ITERATION_COLORS = dict(zip(ITERATIONS[1:], ("#84b9f3", "#338ced", "#1b64be", "#0e3d7e")))
# Lap times of configurations below this finish rate in % rest on too few laps and are not drawn
MIN_FINISH_FOR_TIME = 50
LAP_LABEL = f"Mean lap time (s)\n(configs ≥ {MIN_FINISH_FOR_TIME} % finished)"

plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "figure.titlesize": 13})


def load(pattern: str) -> list[dict]:
    """Episodes of all files matching the pattern, one per (configuration, seed)."""
    episodes = {}
    for path in sorted(HERE.glob(f"data/{pattern}")):
        with open(path) as f:
            for record in map(json.loads, filter(str.strip, f)):
                episodes[record["config"], record["seed"]] = record
    return list(episodes.values())


def summarize(episodes: list[dict]) -> list[dict]:
    """Finish rate in %, mean lap time of the finished episodes and episode count per config.

    Returns:
        One row per configuration, the best first (highest finish rate, then lowest lap time).
    """
    by_config = {}
    for e in episodes:
        by_config.setdefault(e["config"], []).append(e)
    rows = []
    for name, group in by_config.items():
        first = group[0]
        times = [e["lap_time"] for e in group if e["finished"]]
        rows.append(
            {
                "config": name,
                "n_iterations": first.get("n_iterations", 1),
                "cooling": first.get("cooling", "none"),
                "nu": first.get("nu", np.nan),
                "target_ess": first.get("target_ess", np.nan),
                "finish_rate": 100 * np.mean([e["finished"] for e in group]),
                "lap_time": np.mean(times) if times else np.nan,
                "episodes": len(group),
            }
        )
        rows[-1]["time_shown"] = (
            rows[-1]["lap_time"] if rows[-1]["finish_rate"] >= MIN_FINISH_FOR_TIME else np.nan
        )
    return sorted(rows, key=lambda r: (-r["finish_rate"], np.nan_to_num(r["lap_time"], nan=1e9)))


def column(rows: list[dict], name: str) -> list:
    """One column of the summary rows."""
    return [r[name] for r in rows]


def style(ax: plt.Axes) -> None:
    """Recessive axes: no top/right spines, light horizontal grid."""
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)


def select(summary: list[dict], **columns: object) -> list[dict]:
    """Rows whose columns equal the given values (nu up to rounding), by iteration count."""

    def matches(row: dict) -> bool:
        return all(
            np.isclose(row[k], v) if isinstance(v, float) else row[k] == v
            for k, v in columns.items()
        )

    return sorted(filter(matches, summary), key=lambda r: r["n_iterations"])


def plot_lines(summary: list[dict], ess: float) -> None:
    """Finish rate and lap time against the iterations, one panel per cooling mode."""
    at_ess = select(summary, target_ess=float(ess))
    baseline = select(at_ess, n_iterations=1)
    metrics = (("finish_rate", "Finish rate (%)"), ("time_shown", LAP_LABEL))
    fig, axes = plt.subplots(2, 4, figsize=(16, 7), sharex=True, sharey="row")
    for row, (metric, label) in enumerate(metrics):
        for col, mode in enumerate(MODES):
            ax = axes[row, col]
            style(ax)
            if baseline:
                ax.axhline(
                    baseline[0][metric], color=BASELINE, ls="--", lw=1.5, label="1 iteration"
                )
            if mode in ("geometric", "itac"):
                for i, nu in enumerate(NUS):
                    rows = select(at_ess, cooling=mode, nu=nu)
                    ax.plot(
                        column(rows, "n_iterations"),
                        column(rows, metric),
                        color=SERIES[i],
                        lw=2,
                        marker=MARKERS[i],
                        ms=7,
                        label=f"ν = {nu}",
                    )
            else:
                rows = select(at_ess, cooling=mode)
                ax.plot(
                    column(rows, "n_iterations"),
                    column(rows, metric),
                    color=SERIES[0],
                    lw=2,
                    marker="o",
                    ms=7,
                    label=mode,
                )
            ax.set_xscale("log", base=2)
            ax.set_xticks(ITERATIONS[1:], [str(n) for n in ITERATIONS[1:]])
            if row == 0:
                ax.set_title(MODE_LABELS[mode])
                ax.set_ylim(-3, 103)
            else:
                ax.set_xlabel("MPPI iterations per control step")
            if col == 0:
                ax.set_ylabel(label)
    axes[0, 2].legend(frameon=False, fontsize=8)
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle(
        f"Tuned spline MPCC++, 4096 samples, target ESS {ess}, seeds 300–319 (dashed: 1 iteration)"
    )
    fig.tight_layout()
    fig.savefig(PLOTS / f"lines_ess{ess}.png", dpi=120)
    plt.close(fig)


def heatmap(ax: plt.Axes, values: np.ndarray, xticks: list, yticks: list, metric: str) -> None:
    """Annotated heatmap of one metric; darker is better (higher finish rate, lower lap time)."""
    cmap = SEQUENTIAL if metric == "finish_rate" else SEQUENTIAL_R
    image = ax.imshow(values, cmap=cmap, aspect="auto")
    ax.set_xticks(range(len(xticks)), xticks)
    ax.set_yticks(range(len(yticks)), yticks)
    norm = image.norm
    for (i, j), value in np.ndenumerate(values):
        if np.isnan(value):
            continue
        dark = norm(value) > 0.5 if metric == "finish_rate" else norm(value) < 0.5
        text = f"{value:.0f}" if metric == "finish_rate" else f"{value:.2f}"
        ax.text(
            j, i, text, ha="center", va="center", fontsize=7, color="white" if dark else "#1a1a1a"
        )


def table(
    rows: list[dict], index: str, columns: str, metric: str, xs: tuple, ys: tuple
) -> np.ndarray:
    """Metric values as a (len(ys), len(xs)) array, NaN where a configuration is missing."""
    values = np.full((len(ys), len(xs)), np.nan)
    for r in rows:
        i = int(np.argmin(np.abs(np.array(ys) - r[index])))
        j = int(np.argmin(np.abs(np.array(xs) - r[columns])))
        values[i, j] = r[metric]
    return values


def plot_heatmaps(summary: list[dict], ess_values: tuple) -> None:
    """Target ESS × nu per iteration count for the cooling modes, target ESS × J without."""
    for metric, file_key, label in (
        ("finish_rate", "finish_rate", "finish rate (%)"),
        (
            "time_shown",
            "lap_time",
            f"mean lap time (s), configs ≥ {MIN_FINISH_FOR_TIME} % finished",
        ),
    ):
        for mode in ("geometric", "itac"):
            fig, axes = plt.subplots(1, 4, figsize=(16, 4.5), sharey=True)
            for ax, n in zip(axes, ITERATIONS[1:]):
                rows = select(summary, cooling=mode, n_iterations=n)
                heatmap(
                    ax,
                    table(rows, "target_ess", "nu", metric, NUS, ess_values),
                    list(NUS),
                    list(ess_values),
                    metric,
                )
                ax.set_title(f"{n} iterations")
                ax.set_xlabel("ν")
            axes[0].set_ylabel("target ESS")
            fig.suptitle(f"{mode} cooling: {label}")
            fig.tight_layout()
            fig.savefig(PLOTS / f"heatmap_{mode}_{file_key}.png", dpi=120)
            plt.close(fig)
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True)
        for ax, mode in zip(axes, ("adaptive", "fixed_lambda")):
            rows = [r for r in summary if r["cooling"] in (mode, "none")]
            heatmap(
                ax,
                table(rows, "target_ess", "n_iterations", metric, ITERATIONS, ess_values),
                list(ITERATIONS),
                list(ess_values),
                metric,
            )
            ax.set_title(f"{mode} (column 1: one iteration)")
            ax.set_xlabel("MPPI iterations per control step")
        axes[0].set_ylabel("target ESS")
        fig.suptitle(f"No cooling: {label}")
        fig.tight_layout()
        fig.savefig(PLOTS / f"heatmap_no_cooling_{file_key}.png", dpi=120)
        plt.close(fig)


def plot_tradeoff(summary: list[dict], name: str, title: str) -> None:
    """Finish rate against lap time of every configuration: one panel per mode, color by J."""
    baseline = select(summary, cooling="none")
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.8), sharex=True, sharey=True)
    for ax, mode in zip(axes, MODES):
        style(ax)
        ax.scatter(
            column(baseline, "lap_time"),
            column(baseline, "finish_rate"),
            color=BASELINE,
            marker="*",
            s=120,
            label="1 iteration",
            zorder=4,
        )
        for n, color in ITERATION_COLORS.items():
            rows = select(summary, cooling=mode, n_iterations=n)
            ax.scatter(
                column(rows, "lap_time"),
                column(rows, "finish_rate"),
                color=color,
                s=40,
                edgecolor="white",
                linewidth=0.8,
                label=f"{n} iterations",
                zorder=3,
            )
        ax.set_title(MODE_LABELS[mode])
        ax.set_xlabel("Mean lap time of finished episodes (s)")
    axes[0].set_ylabel("Finish rate (%)")
    axes[0].legend(frameon=False, loc="lower right")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(PLOTS / name, dpi=120)
    plt.close(fig)


def fastest_safe(rows: list[dict]) -> float:
    """Lowest mean lap time among the rows that finished every episode, NaN if none did."""
    times = [r["lap_time"] for r in rows if r["finish_rate"] == 100]
    return min(times) if times else np.nan


def plot_overview(summary: list[dict]) -> None:
    """Mean finish rate and fastest fully finishing lap time against J, per cooling mode."""
    baseline = select(summary, cooling="none")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax in axes:
        style(ax)
        ax.set_xscale("log", base=2)
        ax.set_xticks(ITERATIONS, [str(n) for n in ITERATIONS])
        ax.set_xlabel("MPPI iterations per control step")
    for i, mode in enumerate(MODES):
        finish = [np.mean(column(baseline, "finish_rate"))]
        fastest = [fastest_safe(baseline)]
        for n in ITERATIONS[1:]:
            rows = select(summary, cooling=mode, n_iterations=n)
            finish.append(np.mean(column(rows, "finish_rate")))
            fastest.append(fastest_safe(rows))
        style_args = {"color": SERIES[i], "lw": 2, "marker": MARKERS[i], "ms": 8}
        axes[0].plot(ITERATIONS, finish, label=MODE_LABELS[mode], **style_args)
        axes[1].plot(ITERATIONS, fastest, label=MODE_LABELS[mode], **style_args)
    axes[0].set_ylabel("Finish rate (%), mean over target ESS and ν")
    axes[0].set_ylim(0, 103)
    axes[1].set_ylabel("Fastest mean lap time (s)\namong configs finishing 20/20")
    axes[0].legend(frameon=False, loc="lower left")
    fig.suptitle("Overview, stage 1 (seeds 300–319); J = 1 is plain MPPI")
    fig.tight_layout()
    fig.savefig(PLOTS / "overview_stage1.png", dpi=120)
    plt.close(fig)


def plot_ess_frontier(summary: list[dict], ess_values: tuple) -> None:
    """Fastest fully finishing lap time per target ESS, per mode, against plain MPPI."""
    fig, ax = plt.subplots(figsize=(8, 5))
    style(ax)
    groups = (("none", BASELINE, "*"),) + tuple(zip(MODES, SERIES, MARKERS))
    for mode, color, marker in groups:
        times = [fastest_safe(select(summary, cooling=mode, target_ess=e)) for e in ess_values]
        ax.plot(
            ess_values,
            times,
            color=color,
            lw=2,
            ls="--" if mode == "none" else "-",
            marker=marker,
            ms=10 if mode == "none" else 7,
            label=MODE_LABELS[mode],
        )
    ax.set_xscale("log")
    ax.set_xticks(ess_values, [str(e) for e in ess_values])
    ax.minorticks_off()
    ax.set_xlabel("Target ESS (fraction of samples)")
    ax.set_ylabel("Fastest mean lap time (s)\namong configs finishing 20/20")
    ax.legend(frameon=False)
    ax.set_title("Best over J and ν per target ESS, stage 1 (seeds 300–319)")
    fig.tight_layout()
    fig.savefig(PLOTS / "ess_frontier_stage1.png", dpi=120)
    plt.close(fig)


def plot_ranking(summary: list[dict], name: str, title: str) -> None:
    """Finish rate and lap time of a few configurations, best first."""
    rows = summary[::-1]
    colors = [
        BASELINE if r["cooling"] == "none" else SERIES[MODES.index(r["cooling"])] for r in rows
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.4 * len(rows) + 1.5), sharey=True)
    for ax, metric, label in zip(
        axes, ("finish_rate", "lap_time"), ("Finish rate (%)", "Mean lap time (s), finished")
    ):
        style(ax)
        ax.grid(axis="x", color="#e5e5e5", linewidth=0.8)
        ax.scatter(column(rows, metric), range(len(rows)), color=colors, s=60, zorder=3)
        for y, value in enumerate(column(rows, metric)):
            ax.annotate(
                f"{value:.1f}" if metric == "finish_rate" else f"{value:.2f}",
                (value, y),
                textcoords="offset points",
                xytext=(7, -3),
                fontsize=8,
            )
        ax.set_xlabel(label)
    axes[0].set_xlim(max(0, min(column(rows, "finish_rate")) - 5), 104)
    axes[0].set_yticks(range(len(rows)), column(rows, "config"), fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(PLOTS / name, dpi=120)
    plt.close(fig)


def markdown(summary: list[dict]) -> str:
    """The summary as a Markdown table."""
    lines = ["| Configuration | Finish rate | Lap time (s) | Episodes |", "|---|---|---|---|"]
    for r in summary:
        lines.append(
            f"| `{r['config']}` | {r['finish_rate']:.1f} % | {r['lap_time']:.2f} | "
            f"{r['episodes']} |"
        )
    return "\n".join(lines)


def main() -> None:
    """Write every plot and print the tables."""
    PLOTS.mkdir(exist_ok=True)
    stage1 = summarize(load("stage1_*.jsonl"))
    ess_values = tuple(sorted(set(column(stage1, "target_ess")), reverse=True))
    for ess in ess_values:
        plot_lines(stage1, ess)
    plot_heatmaps(stage1, ess_values)
    plot_overview(stage1)
    plot_ess_frontier(stage1, ess_values)
    plot_tradeoff(stage1, "tradeoff_stage1.png", "Stage 1: every configuration, seeds 300–319")
    plot_ranking(stage1[:20], "ranking_stage1.png", "Stage 1: best 20, seeds 300–319")
    print("## Stage 1, best 20\n\n" + markdown(stage1[:20]))
    if list(HERE.glob("data/stage2*.jsonl")):
        stage2 = summarize(load("stage2*.jsonl"))
        plot_ranking(stage2, "ranking_stage2.png", "Stage 2: seeds 300–499")
        print("\n## Stage 2\n\n" + markdown(stage2))


if __name__ == "__main__":
    main()
