"""Checks of a flight log for testing the L1-augmented MPPI controllers on the real drone.

Each function answers one question from a `LoadedFlight` (see `lsy_drone_racing.utils.flight_log`)
and returns None when the log lacks what it needs: L1 internals exist only in logs of
`AttitudeL1MPPI` and its subclasses, onboard telemetry and the `timing` event only in lab logs.

- Does the L1 thrust estimate match the drone? `measured_thrust_offset` derives the thrust offset
  that the L1 controller should estimate (`sigma_m[:, 0]`) from the IMU's specific force.
- How often do the limits hold the compensation back? `held_back_shares`.
- How often do the motors saturate? `motor_saturation`, from the requested motor commands.
- How large is the delay that `delay_s` should compensate? `state_age_ms`, `command_latency_s`.

Telemetry clocks: every sample has its arrival time `t` (host clock, with the radio's latency and
jitter) and the firmware's timestamp. The two clocks run at slightly different rates (the
Crazyflie's about 0.15 % slower, i.e. about 40 ms over a flight), so `telemetry_time` maps the
firmware timestamps to the host clock with an offset and a rate: the line below all arrival
delays that is as close to them as possible. Mapped times are late by the shortest radio delay (a
few ms).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from crazyflow.dynamics import Dynamics, load_params
from scipy.spatial.transform import Rotation as R

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from lsy_drone_racing.utils.flight_log import LoadedFlight

GRAVITY = 9.81  # m/s^2, the unit of the IMU's acc.z
TAKEOFF_CLIMB = 0.05  # m above the start at which the L1 controller starts, as `AttitudeMPPI`
MOTOR_CMD_MAX = 65535  # largest motor command; a larger request (motor.m1req) is clipped
LATENCY_SEARCH_S = 0.2  # largest command latency that `command_latency_s` considers
LATENCY_RESOLUTION_S = 0.001  # s, step of the delays tried
CORR_TIE_TOL = 1e-6  # correlations closer than this count as equal
HELD_BACK_TOL = 1e-6  # N or rad: a smaller difference between desired and applied is rounding


def drone_params(flight: LoadedFlight) -> dict:
    """Parameters of the fitted `so_rpy_rotor_drag` model that the controllers plan with."""
    return load_params(Dynamics.so_rpy_rotor_drag, flight.meta["drone_model"])


def airborne(steps: dict[str, NDArray]) -> NDArray[np.bool_]:
    """Steps (T,) at which the drone is above its takeoff height, where the L1 controller runs."""
    z = steps["pos"][:, 2]
    return z > z[0] + TAKEOFF_CLIMB


def telemetry_time(stream: dict[str, NDArray]) -> NDArray[np.floating]:
    """Sample times (N,) of a telemetry stream in the host clock of the steps' `t`, in s.

    The arrival time minus the firmware time is the clock offset (a line over the firmware time,
    as the clocks drift) plus the radio delay (never negative). The offset is taken as the line
    below all these differences with the smallest mean gap to them.
    """
    fw_s = stream["fw_time_ms"].astype(np.float64) / 1e3
    slope, intercept = _line_below(fw_s, stream["t"] - fw_s)
    return fw_s + intercept + slope * fw_s


def _line_below(x: NDArray, y: NDArray) -> tuple[float, float]:
    """Line y = intercept + slope x below all points with the smallest mean gap to them.

    The mean gap is the gap at the mean x, so the line is the edge of the points' lower convex
    hull above the mean x.

    Args:
        x: Abscissas (N,), N >= 1.
        y: Ordinates (N,).

    Returns:
        slope and intercept of the line.
    """
    order = np.lexsort((y, x))
    xs, ys = x[order], y[order]
    hull: list[int] = []  # monotone chain: indices of the lower hull, left to right
    for i in range(len(xs)):
        while len(hull) >= 2:
            a, b = hull[-2], hull[-1]
            cross = (xs[b] - xs[a]) * (ys[i] - ys[a]) - (ys[b] - ys[a]) * (xs[i] - xs[a])
            if cross > 0:
                break
            hull.pop()
        hull.append(i)
    if len(hull) == 1 or xs[hull[0]] == xs[hull[-1]]:
        return 0.0, float(ys[hull].min())
    k = int(np.clip(np.searchsorted(xs[hull], x.mean()), 1, len(hull) - 1))
    a, b = hull[k - 1], hull[k]
    slope = (ys[b] - ys[a]) / (xs[b] - xs[a])
    return float(slope), float(ys[a] - slope * xs[a])


def measured_thrust_offset(flight: LoadedFlight) -> NDArray[np.floating] | None:
    """Thrust offset (T,) in command newtons that the L1 controller should estimate, from the IMU.

    The L1 controller models the thrust along the body z axis as `cmd_f_coef * (thrust_est + u_l1
    + sigma)` plus the model's drag, where `thrust_est` is MPPI's lagged thrust state and `u_l1`
    its thrust compensation. The IMU measures the specific force along the body z axis, `acc.z`
    in g, so the offset is the measured thrust minus the modelled one:

        sigma = (m g acc.z - drag_z - acc_coef) / cmd_f_coef - thrust_est - u_l1

    with drag_z the model's drag force along the body z axis. Mass errors appear here as they do in
    the L1 estimate. acc.z is interpolated to the step times.

    Args:
        flight: A lab flight of an L1 controller with the `telemetry_thrust` stream.

    Returns:
        The offset at every step, or None if the log lacks the L1 internals or the stream.
    """
    s = flight.steps
    stream = flight.streams.get("telemetry_thrust")
    if "u_l1" not in s or stream is None or "acc.z" not in stream:
        return None
    p = drone_params(flight)
    acc_z = np.interp(s["t"], telemetry_time(stream), stream["acc.z"].astype(np.float64))
    vel_body = R.from_quat(s["quat"]).inv().apply(s["vel"])
    drag_z = np.asarray(p["drag_matrix"])[2, 2] * vel_body[:, 2]
    thrust = (p["mass"] * GRAVITY * acc_z - drag_z - p["acc_coef"]) / p["cmd_f_coef"]
    return thrust - s["thrust_est"] - s["u_l1"][:, 3]


def offset_agreement(estimate: NDArray, measured: NDArray) -> dict[str, float]:
    """How well an estimated offset follows the measured one.

    Args:
        estimate: Estimated offset (T,).
        measured: Measured offset (T,).

    Returns:
        Mean of both, the mean difference (bias), the RMS difference, and their correlation.
    """
    diff = estimate - measured
    corr = np.corrcoef(estimate, measured)[0, 1] if np.std(estimate) * np.std(measured) else np.nan
    return {
        "mean_estimate": float(np.mean(estimate)),
        "mean_measured": float(np.mean(measured)),
        "bias": float(np.mean(diff)),
        "rmse": float(np.sqrt(np.mean(diff**2))),
        "corr": float(corr),
    }


def held_back_shares(steps: dict[str, NDArray], mask: NDArray) -> dict[str, float] | None:
    """Share of the masked steps at which the limits held the L1 compensation back.

    Args:
        steps: Steps of an L1 flight, with `u_l1` (applied) and `u_l1_desired` (before the caps
            and the action limits), both [roll, pitch, yaw, thrust].
        mask: Steps (T,) to count, e.g. `airborne`.

    Returns:
        Shares for the thrust and for any of the angles, or None without L1 internals.
    """
    if "u_l1" not in steps or not mask.any():
        return None
    held = np.abs(steps["u_l1_desired"] - steps["u_l1"])[mask] > HELD_BACK_TOL
    return {"thrust": float(held[:, 3].mean()), "angles": float(held[:, :3].any(axis=1).mean())}


def thrust_at_limit(flight: LoadedFlight, mask: NDArray) -> float:
    """Share of the masked steps at which the thrust command is at the drone's thrust limit."""
    limit = 4 * drone_params(flight)["thrust_max"]
    return float((flight.steps["action"][mask, 3] >= limit - HELD_BACK_TOL).mean())


def motor_saturation(
    flight: LoadedFlight, t_start: float, t_end: float
) -> dict[str, float | list[float]] | None:
    """How often the firmware requested more than a motor can give, between two times.

    Args:
        flight: A lab flight with the `telemetry_motors` stream.
        t_start: Start of the interval in the clock of the steps' `t`, e.g. the takeoff.
        t_end: End of the interval.

    Returns:
        Share of the samples with any motor saturated, the share per motor, and the longest
        saturated stretch in s; None if the log lacks the stream or has no sample in the interval.
    """
    stream = flight.streams.get("telemetry_motors")
    names = [f"motor.m{i}req" for i in range(1, 5)]
    if stream is None or not all(n in stream for n in names):
        return None
    t = telemetry_time(stream)
    inside = (t >= t_start) & (t <= t_end)
    if not inside.any():
        return None
    saturated = np.stack([stream[n][inside].astype(np.int64) > MOTOR_CMD_MAX for n in names], 1)
    any_saturated = saturated.any(axis=1)
    return {
        "any": float(any_saturated.mean()),
        "per_motor": saturated.mean(axis=0).tolist(),
        "longest_s": _longest_run(any_saturated) * _median_period(t[inside]),
    }


def state_age_ms(flight: LoadedFlight) -> NDArray[np.floating] | None:
    """Age (E,) in ms of the state estimate at the start of every step, from event `timing`."""
    events = flight.events.get("timing")
    if not events:
        return None
    timing = np.stack([data for _, data in events])
    return 1e3 * (timing[:, 0] - timing[:, 2])


def command_latency_s(flight: LoadedFlight, mask: NDArray) -> float | None:
    """Delay in s from sending a thrust command to the firmware receiving it.

    Every telemetry sample of `ctrltarget.thrust` is the command the firmware held at its sample
    time, so it equals the command sent one delay earlier. Returns the delay at which the samples
    correlate best with the sent commands. The firmware clock is mapped as in `telemetry_time`, so
    the result is late by the shortest radio delay.

    Args:
        flight: A lab flight with the `telemetry_thrust` stream.
        mask: Steps (T,) whose commands to use, e.g. `airborne`.

    Returns:
        The delay, or None if the log lacks the stream or has too few masked steps.
    """
    stream = flight.streams.get("telemetry_thrust")
    s = flight.steps
    if stream is None or "ctrltarget.thrust" not in stream or mask.sum() < 10:
        return None
    t_sent = s["t"] + s["compute_ms"] / 1e3
    sent = s["action"][:, 3].astype(np.float64)
    t_recv = telemetry_time(stream)
    inside = (t_recv >= t_sent[mask][0]) & (t_recv <= t_sent[mask][-1])
    received = stream["ctrltarget.thrust"][inside].astype(np.float64)
    lags = np.arange(0.0, LATENCY_SEARCH_S, LATENCY_RESOLUTION_S)
    corr = np.array([_corr(received, _hold(t_sent, sent, t_recv[inside] - lag)) for lag in lags])
    if np.all(np.isnan(corr)):
        return None
    # Delays between two command or sample times fit equally well: take the middle of the best ones
    best = np.flatnonzero(corr >= np.nanmax(corr) - CORR_TIE_TOL)
    return float(lags[best].mean())


def summarize(flight: LoadedFlight) -> dict:
    """All checks of one flight as one flat dict; a value is None if the log lacks its data.

    Shares and statistics are over the airborne steps (see `airborne`). `suggested_delay_s` is the
    median state age plus the median compute time plus the command latency: the delay from the
    measured state to the drone receiving the command computed from it, the value for `delay_s`.
    """
    s, meta = flight.steps, flight.meta
    mask = airborne(s)
    out: dict = {
        "flight_id": meta["flight_id"],
        "controller": meta["controller"],
        "end_reason": meta["end_reason"],
        "gates_passed": meta["gates_passed"],
        "duration_s": meta["duration"],
        "battery_mah": meta.get("battery_mah"),  # absent in logs from before the field existed
        "note": meta.get("note") or None,
        "airborne_s": float(mask.sum() * _median_period(s["t"])),
        "thrust_cmd_at_limit": thrust_at_limit(flight, mask) if mask.any() else None,
        "compute_ms_median": float(np.median(s["compute_ms"])),
    }
    held = held_back_shares(s, mask)
    out["l1_thrust_held_back"] = None if held is None else held["thrust"]
    out["l1_angles_held_back"] = None if held is None else held["angles"]
    if "sigma_m" in s and mask.any():
        sigma = s["sigma_m"][mask]
        out["sigma_thrust_mean_n"] = float(sigma[:, 0].mean())
        for i, name in enumerate(("roll", "pitch", "yaw"), start=1):
            out[f"sigma_{name}_mean_rad"] = float(sigma[:, i].mean())
        out["sigma_side_force_mean_n"] = s["sigma_um"][mask].mean(axis=0).tolist()
    measured = measured_thrust_offset(flight)
    if measured is not None and mask.any():
        agreement = offset_agreement(s["sigma_m"][mask, 0], measured[mask])
        out |= {f"thrust_offset_{k}": v for k, v in agreement.items()}
    t_air = s["t"][mask]
    saturation = motor_saturation(flight, t_air[0], t_air[-1]) if mask.any() else None
    out["motor_saturated"] = None if saturation is None else saturation["any"]
    out["motor_saturated_per_motor"] = None if saturation is None else saturation["per_motor"]
    out["motor_saturated_longest_s"] = None if saturation is None else saturation["longest_s"]
    age = state_age_ms(flight)
    out["state_age_ms_median"] = None if age is None else float(np.median(age))
    out["state_age_ms_p95"] = None if age is None else float(np.percentile(age, 95))
    latency = command_latency_s(flight, mask)
    out["command_latency_ms"] = None if latency is None else 1e3 * latency
    out["suggested_delay_s"] = (
        None
        if age is None or latency is None
        else float(np.median(age) / 1e3 + out["compute_ms_median"] / 1e3 + latency)
    )
    return out


def _hold(t: NDArray, values: NDArray, at: NDArray) -> NDArray:
    """Values held constant from each sample time to the next (zero-order hold), at times `at`."""
    idx = np.searchsorted(t, at, side="right") - 1
    out = values[np.clip(idx, 0, len(values) - 1)].astype(np.float64)
    out[idx < 0] = np.nan  # before the first sample
    return out


def _corr(a: NDArray, b: NDArray) -> float:
    """Pearson correlation of two series, ignoring NaNs; NaN if either is constant."""
    ok = ~(np.isnan(a) | np.isnan(b))
    if ok.sum() < 2 or np.std(a[ok]) == 0 or np.std(b[ok]) == 0:
        return np.nan
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


def _median_period(t: NDArray) -> float:
    """Median time between samples in s, 0 for fewer than two samples."""
    return float(np.median(np.diff(t))) if len(t) > 1 else 0.0


def _longest_run(flags: NDArray[np.bool_]) -> int:
    """Length of the longest stretch of consecutive True values."""
    longest = current = 0
    for flag in flags:
        current = current + 1 if flag else 0
        longest = max(longest, current)
    return longest
