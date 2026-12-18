from pathlib import Path

import numpy as np
import pytest

from lsy_drone_racing.utils.flight_log import FlightLog, FlightMeta, StepRecord, load_flight


def _meta() -> FlightMeta:
    race_cfg = {"env": {"track": {"gate_order": [1, 2]}}}
    return FlightMeta(
        flight_id="cf0_test", source="real", drone_name="cf0", drone_model="cf21B_500",
        controller="attitude_mppi.py", config="real_track.toml", race_cfg=race_cfg,
        controller_cfg={}, battery_vbat=4.12, battery_level=95, battery_mah=500,
        note="new props",
    )  # fmt: skip


def _step(t: float) -> StepRecord:
    z3, z4 = np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0])
    return StepRecord(
        t=t, pos=z3, quat=z4, vel=z3, ang_vel=z3, action=np.array([0, 0, 0, 0.4]),
        n_gates_passed=0, gates_pos=np.zeros((2, 3)), gates_quat=np.zeros((2, 4)),
        gates_visited=np.zeros(2, bool), obstacles_pos=np.zeros((1, 3)),
        obstacles_visited=np.zeros(1, bool), compute_ms=1.0,
    )  # fmt: skip


@pytest.mark.unit
def test_streams_round_trip(tmp_path: Path):
    log = FlightLog(_meta())
    for k in range(3):
        log.append(_step(0.02 * k))
    telemetry = {
        "t": np.array([0.0, 0.01, 0.02]),
        "fw_time_ms": np.array([100, 110, 120]),
        "pm.vbat": np.array([4.0, 3.9, 3.8], dtype=np.float32),
        "motor.m1": np.array([30000, 40000, 65535], dtype=np.uint16),
    }
    log.stream("telemetry_thrust", telemetry)
    flight = load_flight(log.save(tmp_path))

    assert set(flight.streams) == {"telemetry_thrust"}
    for key, values in telemetry.items():
        np.testing.assert_array_equal(flight.streams["telemetry_thrust"][key], values)
    assert "streams" not in str(list(flight.steps)), "Stream fields leaked into the steps"
    assert flight.steps["t"].shape == (3,)
    assert flight.meta["battery_vbat"] == pytest.approx(4.12)
    assert flight.meta["battery_mah"] == 500
    assert flight.meta["note"] == "new props"


@pytest.mark.unit
def test_stream_validation():
    log = FlightLog(_meta())
    with pytest.raises(ValueError, match="no field t"):
        log.stream("s", {"x": np.zeros(2)})
    with pytest.raises(ValueError, match="differ in length"):
        log.stream("s", {"t": np.zeros(2), "x": np.zeros(3)})
