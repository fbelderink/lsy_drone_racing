"""Check flight logs of the L1-augmented MPPI controllers, see `lsy_drone_racing.utils.l1_analysis`.

Prints a report per flight: does the L1 thrust estimate match what the IMU measured, how often its
limits held the compensation back, how often the motors saturated, and how large the delay is that
`delay_s` should compensate. Logs of other controllers get the checks that do not need the L1
internals (saturation, delay), so they can serve as a comparison. With several logs, a table with
one row per flight follows.

Run as:

    $ python scripts/logging/analyze_l1.py                          # latest log in logs/flights
    $ python scripts/logging/analyze_l1.py logs/flights/2026-12-19/*.npz
    $ python scripts/logging/analyze_l1.py <log.npz> ... --out results.jsonl   # also as JSON lines
"""

from __future__ import annotations

import json
from pathlib import Path

import crazyflow  # noqa: F401, configures scipy, so it must be imported before it
import fire

from lsy_drone_racing.utils.flight_log import load_flight
from lsy_drone_racing.utils.l1_analysis import summarize

ROOT = Path(__file__).parents[2]

# Report lines: (label, key of `summarize`, format of the value)
REPORT = [
    ("outcome", "end_reason", "{}"),
    ("battery", "battery_mah", "{} mAh"),
    ("note", "note", "{}"),
    ("gates passed", "gates_passed", "{}"),
    ("airborne", "airborne_s", "{:.2f} s"),
    ("thrust command at the limit", "thrust_cmd_at_limit", "{:.1%} of airborne steps"),
    ("L1 thrust held back by limits", "l1_thrust_held_back", "{:.1%}"),
    ("L1 angles held back by limits", "l1_angles_held_back", "{:.1%}"),
    ("L1 thrust offset, mean", "sigma_thrust_mean_n", "{:+.4f} N"),
    ("  measured by the IMU, mean", "thrust_offset_mean_measured", "{:+.4f} N"),
    ("  estimate - measured, mean", "thrust_offset_bias", "{:+.4f} N"),
    ("  estimate - measured, RMS", "thrust_offset_rmse", "{:.4f} N"),
    ("  correlation", "thrust_offset_corr", "{:.2f}"),
    ("L1 roll offset, mean", "sigma_roll_mean_rad", "{:+.4f} rad"),
    ("L1 pitch offset, mean", "sigma_pitch_mean_rad", "{:+.4f} rad"),
    ("L1 yaw offset, mean", "sigma_yaw_mean_rad", "{:+.4f} rad"),
    ("L1 side force (body x, y), mean", "sigma_side_force_mean_n", "{}"),
    ("motor saturated (any)", "motor_saturated", "{:.1%} of airborne samples"),
    ("  per motor m1-m4", "motor_saturated_per_motor", "{}"),
    ("  longest stretch", "motor_saturated_longest_s", "{:.2f} s"),
    ("state age, median / p95", "state_age_ms_median", "{:.1f} ms"),
    ("compute time, median", "compute_ms_median", "{:.1f} ms"),
    ("command latency", "command_latency_ms", "{:.0f} ms"),
    ("suggested delay_s", "suggested_delay_s", "{:.3f} s"),
]

# Columns of the table over several flights: (header, key, format)
TABLE = [
    ("flight", "flight_id", "{}"),
    ("controller", "controller", "{}"),
    ("end", "end_reason", "{}"),
    ("gates", "gates_passed", "{}"),
    ("time s", "duration_s", "{:.2f}"),
    ("mAh", "battery_mah", "{}"),
    ("T limit", "thrust_cmd_at_limit", "{:.0%}"),
    ("L1 T held", "l1_thrust_held_back", "{:.0%}"),
    ("sigma T", "sigma_thrust_mean_n", "{:+.3f}"),
    ("IMU T", "thrust_offset_mean_measured", "{:+.3f}"),
    ("corr", "thrust_offset_corr", "{:.2f}"),
    ("sat", "motor_saturated", "{:.0%}"),
    ("delay s", "suggested_delay_s", "{:.3f}"),
]


def main(*paths: str, log_dir: str = "logs/flights", out: str | None = None):
    """Print the L1 checks of flight logs.

    Args:
        paths: Flight logs. None checks the most recent log in `log_dir`.
        log_dir: Directory of the flight logs, relative to the repository root.
        out: Also write every flight's results as one JSON line to this file.
    """
    files = [Path(p) for p in paths] or [_latest_log(ROOT / log_dir)]
    results = [summarize(load_flight(f)) for f in files]
    for result in results:
        print(_report(result) + "\n")
    if len(results) > 1:
        print(_table(results))
    if out is not None:
        with open(out, "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in results)


def _latest_log(directory: Path) -> Path:
    logs = sorted(directory.glob("*/*.npz"), key=lambda p: p.stat().st_mtime)
    if not logs:
        raise FileNotFoundError(f"No flight logs in {directory}")
    return logs[-1]


def _fmt(value: object, fmt: str) -> str:
    """A value in its format; '-' if the log lacked its data."""
    if value is None:
        return "-"
    if isinstance(value, list):
        return "[" + ", ".join(f"{v:.3g}" for v in value) + "]"
    return fmt.format(value)


def _report(result: dict) -> str:
    lines = [f"== {result['flight_id']} ({result['controller']})"]
    width = max(len(label) for label, _, _ in REPORT)
    for label, key, fmt in REPORT:
        value = _fmt(result.get(key), fmt)
        if key == "state_age_ms_median" and result.get("state_age_ms_p95") is not None:
            value += f" / {result['state_age_ms_p95']:.1f} ms"
        lines.append(f"{label:<{width}}  {value}")
    return "\n".join(lines)


def _table(results: list[dict]) -> str:
    rows = [[header for header, _, _ in TABLE]]
    rows += [[_fmt(r.get(key), fmt) for _, key, fmt in TABLE] for r in results]
    widths = [max(len(row[i]) for row in rows) for i in range(len(TABLE))]
    return "\n".join("  ".join(c.ljust(w) for c, w in zip(row, widths)) for row in rows)


if __name__ == "__main__":
    fire.Fire(main)
