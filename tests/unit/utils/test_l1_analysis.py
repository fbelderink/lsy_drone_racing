import numpy as np
import pytest

from lsy_drone_racing.utils.flight_log import LoadedFlight
from lsy_drone_racing.utils.l1_analysis import (
    GRAVITY,
    MOTOR_CMD_MAX,
    airborne,
    command_latency_s,
    drone_params,
    held_back_shares,
    measured_thrust_offset,
    motor_saturation,
    state_age_ms,
    summarize,
    telemetry_time,
)

DT = 0.02
N = 500  # 10 s
FW_OFFSET_MS = 123_456  # firmware clock minus host clock


def _flight(
    l1: bool = True, streams: dict | None = None, events: dict | None = None
) -> LoadedFlight:
    rng = np.random.default_rng(0)
    t = 100.0 + DT * np.arange(N)
    pos = np.zeros((N, 3))
    pos[:, 2] = np.clip(0.01 * np.arange(N), 0, 1)  # climbs, airborne after 6 steps
    steps = {
        "t": t,
        "pos": pos,
        "quat": np.tile([0.0, 0.0, 0.0, 1.0], (N, 1)),
        "vel": np.zeros((N, 3)),
        "action": np.column_stack([np.zeros((N, 3)), 0.4 + 0.05 * rng.standard_normal(N)]),
        "compute_ms": np.full(N, 5.0),
        "n_gates_passed": np.zeros(N, int),
    }
    if l1:
        steps |= {
            "thrust_est": np.full(N, 0.45),
            "u_l1": np.zeros((N, 4)),
            "u_l1_desired": np.zeros((N, 4)),
            "sigma_m": np.zeros((N, 4)),
            "sigma_um": np.zeros((N, 2)),
        }
    meta = {
        "flight_id": "cf0_test", "controller": "c.py", "end_reason": "finished",
        "gates_passed": 2, "duration": float(t[-1] - t[0]), "drone_model": "cf21B_500",
    }  # fmt: skip
    return LoadedFlight(meta, "R", steps, events or {}, streams or {})


def _stream(
    t_true: np.ndarray, downlink: np.ndarray, drift: float = 0.0, **fields: np.ndarray
) -> dict:
    """Telemetry sampled at the true host times t_true, arriving after downlink seconds.

    The firmware clock runs at (1 + drift) times the host clock's rate.
    """
    fw_ms = np.round(1e3 * t_true * (1 + drift)).astype(np.int64) + FW_OFFSET_MS
    return {"t": t_true + downlink, "fw_time_ms": fw_ms} | fields


@pytest.mark.unit
@pytest.mark.parametrize("drift", [0.0, -0.0015, 0.001])
def test_telemetry_time_maps_firmware_clock_to_host(drift: float):
    t_true = 100.0 + 0.01 * np.arange(3000)  # 30 s, the clocks drift apart by up to 45 ms
    downlink = 0.003 + 0.02 * np.random.default_rng(1).random(3000)
    downlink[[170, 2600]] = 0.003  # the fastest samples arrive after the shortest delay
    mapped = telemetry_time(_stream(t_true, downlink, drift))
    np.testing.assert_allclose(mapped, t_true + 0.003, atol=1e-3)


@pytest.mark.unit
def test_measured_thrust_offset_recovers_a_known_offset():
    flight = _flight()
    s, p = flight.steps, drone_params(flight)
    s["u_l1"][:, 3] = 0.02
    s["vel"][:, 2] = 1.5  # climbing: the drag along the body z axis matters
    true_offset = -0.06
    drag_z = np.asarray(p["drag_matrix"])[2, 2] * 1.5
    thrust = p["cmd_f_coef"] * (s["thrust_est"] + s["u_l1"][:, 3] + true_offset) + p["acc_coef"]
    acc_z = (thrust + drag_z) / (p["mass"] * GRAVITY)
    t_true = s["t"]
    flight.streams["telemetry_thrust"] = _stream(t_true, np.zeros(N), **{"acc.z": acc_z})

    np.testing.assert_allclose(measured_thrust_offset(flight), true_offset, atol=1e-6)


@pytest.mark.unit
def test_measured_thrust_offset_needs_l1_internals_and_telemetry():
    assert measured_thrust_offset(_flight()) is None
    flight = _flight(l1=False)
    flight.streams["telemetry_thrust"] = _stream(flight.steps["t"], np.zeros(N), **{"acc.z": 1})
    assert measured_thrust_offset(flight) is None


@pytest.mark.unit
def test_command_latency_recovers_a_known_delay():
    flight = _flight()
    s = flight.steps
    rng = np.random.default_rng(3)
    s["compute_ms"] = rng.uniform(2.0, 9.0, N)  # real compute times vary
    delay = 0.031  # from sending (step time + compute time) to the firmware
    t_true = s["t"][0] + 0.01 * np.arange(1000) + rng.uniform(0, 0.001, 1000)
    t_sent = s["t"] + s["compute_ms"] / 1e3
    idx = np.searchsorted(t_sent + delay, t_true, side="right") - 1
    pwm = 60000 * s["action"][np.clip(idx, 0, N - 1), 3] / 0.8
    downlink = 0.005 + 0.01 * np.random.default_rng(2).random(1000)
    downlink[[3, 900]] = 0.0
    stream = _stream(t_true, downlink, drift=-0.0015, **{"ctrltarget.thrust": pwm})
    flight.streams["telemetry_thrust"] = stream

    latency = command_latency_s(flight, airborne(s))
    assert latency == pytest.approx(delay, abs=0.0015)


@pytest.mark.unit
def test_motor_saturation_counts_requests_above_the_motor_limit():
    flight = _flight()
    t_true = flight.steps["t"][0] + 0.01 * np.arange(100)
    req = np.full((4, 100), 40000)
    req[2, 20:30] = MOTOR_CMD_MAX + 5000  # motor 3 saturated for 10 samples
    req[0, 50] = MOTOR_CMD_MAX + 1
    motors = {f"motor.m{i + 1}req": req[i] for i in range(4)}
    flight.streams["telemetry_motors"] = _stream(t_true, np.zeros(100), **motors)

    result = motor_saturation(flight, t_true[0] - 0.005, t_true[-1] + 0.005)
    assert result["any"] == pytest.approx(0.11)
    assert result["per_motor"] == pytest.approx([0.01, 0.0, 0.1, 0.0])
    assert result["longest_s"] == pytest.approx(0.1)
    assert motor_saturation(_flight(), 0.0, 1.0) is None


@pytest.mark.unit
def test_held_back_shares():
    flight = _flight()
    s = flight.steps
    mask = airborne(s)
    k = np.flatnonzero(mask)
    s["u_l1_desired"][k[:10], 3] = 0.05  # the cap held the thrust back at 10 steps
    s["u_l1_desired"][k[:5], 0] = 0.2
    shares = held_back_shares(s, mask)
    assert shares["thrust"] == pytest.approx(10 / mask.sum())
    assert shares["angles"] == pytest.approx(5 / mask.sum())
    assert held_back_shares(_flight(l1=False).steps, mask) is None


@pytest.mark.unit
def test_state_age_from_timing_event():
    timing = [(k, np.array([10.0 + k, 0.0, 10.0 + k - 0.012])) for k in range(5)]
    np.testing.assert_allclose(state_age_ms(_flight(events={"timing": timing})), 12.0)
    assert state_age_ms(_flight()) is None


@pytest.mark.unit
def test_summarize_without_l1_or_telemetry_gives_none():
    result = summarize(_flight(l1=False))
    assert result["airborne_s"] > 0
    for key in (
        "l1_thrust_held_back",
        "motor_saturated",
        "command_latency_ms",
        "suggested_delay_s",
    ):
        assert result[key] is None
    assert "thrust_offset_rmse" not in result
    assert summarize(_flight())["sigma_thrust_mean_n"] == 0.0
    assert result["battery_mah"] is None and result["note"] is None  # older logs lack them


@pytest.mark.unit
def test_flight_tags_include_the_battery_capacity():
    from lsy_drone_racing.utils.wandb_logs import flight_tags

    meta = {"source": "real", "drone_name": "cf3", "config": "real_track.toml"}
    assert "500mAh" in flight_tags(meta | {"battery_mah": 500})
    assert not any("mAh" in tag for tag in flight_tags(meta))
