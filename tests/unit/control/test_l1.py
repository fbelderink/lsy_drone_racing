from pathlib import Path

import numpy as np
import pytest
from crazyflow.dynamics import Dynamics, load_params
from crazyflow.dynamics.so_rpy_rotor_drag.dynamics import dynamics_euler

from lsy_drone_racing.control.mppi.dynamics import action_limits, hover_thrust
from lsy_drone_racing.control.mppi.l1 import (
    L1Config,
    adaptation_law,
    input_matrices,
    l1_step,
    load_l1_config,
    observer_poles,
    reset_state,
    thrust_shortfall_acc,
)
from lsy_drone_racing.utils.flight_log import FlightLog, FlightMeta, L1MPPIStepRecord, load_flight

PARAMS = load_params(Dynamics.so_rpy_rotor_drag, "cf21B_500")
LO, HI = (np.asarray(a, dtype=np.float64) for a in action_limits(PARAMS))
DT = 0.02


def _true_derivative(x: np.ndarray, cmd: np.ndarray, force_body_xy: np.ndarray) -> np.ndarray:
    """Model with the true command (offsets included) and an extra body-frame x/y force."""
    pos, rpy, vel, drpy, thrust = np.split(x, [3, 6, 9, 12])
    keys = ("mass", "gravity_vec", "thrust_dyn_coef", "acc_coef", "cmd_f_coef", "rpy_coef")
    keys += ("rpy_rates_coef", "cmd_rpy_coef", "drag_matrix")
    out = dynamics_euler(pos, rpy, vel, drpy, cmd, thrust, **{k: PARAMS[k] for k in keys})
    _, g_perp = input_matrices(rpy, PARAMS)
    vel_dot = out[2] + g_perp[:3] @ force_body_xy
    return np.concatenate((out[0], out[1], vel_dot, out[3], out[4]))


def _fly(
    cfg: L1Config,
    cmd_offset: np.ndarray = np.zeros(4),
    force_body_xy: np.ndarray = np.zeros(2),
    seconds: float = 3.0,
    filter_desired: bool = False,
) -> tuple:
    """Hover command from MPPI, a disturbed drone, and the L1 controller closing the loop.

    Returns the last L1 state and the last applied action.
    """
    u_mppi = np.array([0.0, 0.0, 0.0, hover_thrust(PARAMS)])
    x_true = np.zeros(13)
    x_true[2], x_true[12] = 1.0, u_mppi[3]
    state = reset_state(x_true[6:12])
    substeps = 20
    for _ in range(int(seconds / DT)):
        # The controller's thrust estimate is lagged from MPPI's commands only, which hold hover
        x_meas = x_true.copy()
        x_meas[12] = u_mppi[3]
        state, action = l1_step(
            state, x_meas[6:12], x_meas, u_mppi, PARAMS, cfg, DT, LO, HI, filter_desired
        )
        for _ in range(substeps):
            x_true = x_true + DT / substeps * _true_derivative(
                x_true, action + cmd_offset, force_body_xy
            )
    return state, action


@pytest.mark.unit
def test_input_matrices_shapes_and_invertible():
    g, g_perp = input_matrices(np.array([0.3, -0.2, 1.0]), PARAMS)
    assert g.shape == (6, 4) and g_perp.shape == (6, 2)
    assert np.linalg.matrix_rank(np.hstack((g, g_perp))) == 6


@pytest.mark.unit
def test_zero_error_gives_zero_uncertainty():
    g, g_perp = input_matrices(np.zeros(3), PARAMS)
    sigma_m, sigma_um = adaptation_law(np.zeros(6), g, g_perp, observer_poles(L1Config()), DT)
    np.testing.assert_array_equal(sigma_m, 0.0)
    np.testing.assert_array_equal(sigma_um, 0.0)


@pytest.mark.unit
def test_nominal_drone_gets_no_compensation():
    state, _ = _fly(L1Config(), seconds=1.0)
    np.testing.assert_allclose(state.u_l1, 0.0, atol=1e-4)


@pytest.mark.unit
def test_thrust_offset_is_compensated():
    # The drone produces 0.05 N less thrust than commanded, as with a sagging battery
    state, _ = _fly(L1Config(), cmd_offset=np.array([0.0, 0.0, 0.0, -0.05]))
    assert state.sigma_m[0] == pytest.approx(-0.05, abs=0.005)
    assert state.u_l1[3] == pytest.approx(0.05, abs=0.005)


@pytest.mark.unit
def test_angle_offset_is_compensated():
    # The drone rolls 0.03 rad more than commanded, as with a shifted center of mass
    state, _ = _fly(L1Config(), cmd_offset=np.array([0.03, -0.02, 0.0, 0.0]))
    np.testing.assert_allclose(state.sigma_m[1:3], [0.03, -0.02], atol=0.003)
    np.testing.assert_allclose(state.u_l1[:2], [-0.03, 0.02], atol=0.003)


@pytest.mark.unit
def test_translational_only_leaves_angles_alone():
    cfg = L1Config(rotational=False)
    state, _ = _fly(cfg, cmd_offset=np.array([0.03, 0.0, 0.0, -0.05]), seconds=1.0)
    np.testing.assert_array_equal(state.u_l1[:3], 0.0)
    assert state.sigma_m[1] == pytest.approx(0.03, abs=0.003)  # still estimated


@pytest.mark.unit
def test_unmatched_force_is_estimated_not_compensated():
    state, _ = _fly(L1Config(), force_body_xy=np.array([0.01, 0.0]), seconds=1.0)
    assert state.sigma_um[0] == pytest.approx(0.01, abs=0.001)
    np.testing.assert_allclose(state.u_l1, 0.0, atol=1e-3)


@pytest.mark.unit
def test_compensation_is_capped_and_action_clipped():
    cfg = L1Config(max_thrust=0.02, max_angle=0.01)
    state, action = _fly(cfg, cmd_offset=np.array([0.05, 0.0, 0.0, -0.1]), seconds=2.0)
    assert state.u_l1[3] == pytest.approx(0.02)
    assert state.u_l1[0] == pytest.approx(-0.01)
    assert np.all(action >= LO) and np.all(action <= HI)


@pytest.mark.unit
def test_filter_desired_tracks_the_compensation_beyond_the_cap():
    cfg = L1Config(max_thrust=0.02)
    offset = np.array([0.0, 0.0, 0.0, -0.05])
    state, _ = _fly(cfg, cmd_offset=offset, seconds=3.0, filter_desired=True)
    assert state.u_l1[3] == pytest.approx(0.02)
    assert state.u_desired[3] == pytest.approx(0.05, abs=0.005)
    # Without it the filter restarts from the cap every step, so it stays one step above it
    state, _ = _fly(cfg, cmd_offset=offset, seconds=3.0)
    assert 0.02 < state.u_desired[3] < 0.03


@pytest.mark.unit
def test_thrust_shortfall_acc():
    state = reset_state(np.zeros(6))._replace(
        u_l1=np.array([0.0, 0.0, 0.0, 0.02]), u_desired=np.array([0.1, 0.0, 0.0, 0.05])
    )
    acc = thrust_shortfall_acc(state, PARAMS, max_acc=3.0)
    expected = -float(PARAMS["cmd_f_coef"]) * 0.03 / float(PARAMS["mass"])
    np.testing.assert_allclose(acc, [0.0, 0.0, expected], rtol=1e-5)
    assert thrust_shortfall_acc(state, PARAMS, max_acc=0.1)[2] == pytest.approx(-0.1)
    no_shortfall = state._replace(u_desired=state.u_l1)
    np.testing.assert_array_equal(thrust_shortfall_acc(no_shortfall, PARAMS, 3.0), 0.0)


@pytest.mark.unit
def test_load_l1_config_applies_overrides():
    cfg = load_l1_config(overrides={"omega_thrust": 2.0, "rotational": False})
    assert cfg.omega_thrust == 2.0 and cfg.rotational is False
    with pytest.raises(Exception, match="unknown"):
        load_l1_config(overrides={"unknown": 1.0})


@pytest.mark.unit
def test_l1_step_record_round_trip(tmp_path: Path):
    meta = FlightMeta(
        flight_id="sim_test", source="sim", drone_name="sim", drone_model="cf21B_500",
        controller="attitude_l1_mppi.py", config="real_track.toml",
        race_cfg={"env": {"track": {"gate_order": [1]}}}, controller_cfg={},
    )  # fmt: skip
    z3, z4 = np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0])
    record = L1MPPIStepRecord(
        t=0.0, pos=z3, quat=z4, vel=z3, ang_vel=z3, action=np.ones(4), n_gates_passed=0,
        gates_pos=np.zeros((1, 3)), gates_quat=np.zeros((1, 4)), gates_visited=np.zeros(1, bool),
        obstacles_pos=np.zeros((1, 3)), obstacles_visited=np.zeros(1, bool), compute_ms=1.0,
        thrust_est=0.4, dist=z3, progress=0.0, ess=10.0, lam=1.0, mean_path=np.zeros((4, 3)),
        u_mppi=np.ones(4), u_l1=np.full(4, 0.1), u_l1_desired=np.full(4, 0.15),
        sigma_m=np.full(4, 0.2),
        sigma_um=np.full(2, 0.3), z_hat=np.full(6, 0.4),
    )  # fmt: skip
    log = FlightLog(meta)
    log.append(record)
    flight = load_flight(log.save(tmp_path))
    assert flight.record_type == "L1MPPIStepRecord"
    np.testing.assert_allclose(flight.steps["sigma_um"], [[0.3, 0.3]])
    np.testing.assert_allclose(flight.steps["z_hat"], [np.full(6, 0.4)])


@pytest.mark.unit
def test_hybrid_lpf_filters_the_shortfall():
    from types import SimpleNamespace

    from lsy_drone_racing.control.attitude_l1_mppi_hybrid_lpf import AttitudeL1MPPIHybridLPF

    ctrl = AttitudeL1MPPIHybridLPF.__new__(AttitudeL1MPPIHybridLPF)  # no env or MPPI needed
    ctrl._l1 = reset_state(np.zeros(6))._replace(u_desired=np.array([0.0, 0.0, 0.0, 0.03]))
    ctrl._params, ctrl._dist_cfg, ctrl._dt = PARAMS, SimpleNamespace(max=3.0), DT
    ctrl._l1_cfg = L1Config(omega_shortfall=2.0)
    ctrl._dist = np.zeros(3, dtype=np.float32)
    target = thrust_shortfall_acc(ctrl._l1, PARAMS, 3.0)
    ctrl._dist = ctrl._next_dist()
    np.testing.assert_allclose(ctrl._dist, target * (1 - np.exp(-2.0 * DT)), rtol=1e-5)
    for _ in range(500):
        ctrl._dist = ctrl._next_dist()
    np.testing.assert_allclose(ctrl._dist, target, rtol=1e-4)


@pytest.mark.unit
def test_each_l1_controller_loads_its_own_parameter_file():
    from lsy_drone_racing.control.attitude_l1_mppi import AttitudeL1MPPI
    from lsy_drone_racing.control.attitude_l1_mppi_hybrid import AttitudeL1MPPIHybrid
    from lsy_drone_racing.control.attitude_l1_mppi_hybrid_lpf import AttitudeL1MPPIHybridLPF

    classes = (AttitudeL1MPPI, AttitudeL1MPPIHybrid, AttitudeL1MPPIHybridLPF)
    files = [cls._l1_config_file for cls in classes]
    assert len(set(files)) == 3
    for path in files:
        assert path.exists()
        load_l1_config(path)  # raises for unknown keys or wrong types
