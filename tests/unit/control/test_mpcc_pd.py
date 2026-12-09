"""Tests of MPCC++ with samples around a PD path follower (`mpcc/pd_mpcc.py`)."""

from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from crazyflow.dynamics import Dynamics, load_params

from lsy_drone_racing.control.attitude_mppi_mpcc_pp_pd import PARAMS_FILE
from lsy_drone_racing.control.attitude_mppi_mpcc_pp_spline_tuned import (
    PARAMS_FILE as SPLINE_TUNED_FILE,
)
from lsy_drone_racing.control.mpcc.config import MPCCPPParams, PDMPCCPPParams, weights_dict
from lsy_drone_racing.control.mpcc.config import load_params as load_controller_params
from lsy_drone_racing.control.mpcc.cost import ProgressLimits
from lsy_drone_racing.control.mpcc.cost_pp import mpcc_pp_cost
from lsy_drone_racing.control.mpcc.path import ArcLengthPath
from lsy_drone_racing.control.mpcc.pd_mpcc import (
    PROGRESS_MAX_SPEED,
    WINDOW_DS,
    feedback_config,
    path_window,
    pd_mpcc_update,
    window_offsets,
)
from lsy_drone_racing.control.mppi.dynamics import action_limits, discretize, hover_thrust

DT = 0.02
NO_LIMITS = ProgressLimits(v_max=jnp.inf, dv_max=jnp.inf, v_slow=jnp.inf, slack=1.0)
FAR_GATE = jnp.array([[100.0, 100.0, 1.0, 1.0, 0.0, 0.0]])


@pytest.fixture(scope="module")
def model() -> dict:
    return load_params(Dynamics.so_rpy_rotor_drag, "cf21B_500")


@pytest.fixture(scope="module")
def params() -> PDMPCCPPParams:
    return load_controller_params(PDMPCCPPParams, PARAMS_FILE)


def straight_path(length: float = 20.0, n_points: int = 2001) -> ArcLengthPath:
    """Path along the x-axis at 1 m height."""
    positions = np.zeros((n_points, 3))
    positions[:, 0] = np.linspace(0.0, length, n_points)
    positions[:, 2] = 1.0
    tangents = np.tile([1.0, 0.0, 0.0], (n_points, 1))
    return ArcLengthPath(jnp.asarray(length), jnp.asarray(positions), jnp.asarray(tangents))


@pytest.mark.unit
def test_mpcc_values_are_those_of_spline_tuned(params):  # noqa: ANN001
    tuned = load_controller_params(MPCCPPParams, SPLINE_TUNED_FILE)
    for field in dataclasses.fields(MPCCPPParams):
        assert getattr(params, field.name) == getattr(tuned, field.name), field.name


@pytest.mark.unit
def test_feedback_config_maps_the_pd_parameters(params):  # noqa: ANN001
    fc = feedback_config(params.pd)
    assert fc.kp == tuple(params.pd.kp)
    assert fc.v_max == params.pd.pd_v_max
    assert fc.a_lat_max == params.pd.pd_a_lat
    assert fc.a_brake == params.pd.pd_a_brake


@pytest.mark.unit
def test_window_reaches_past_the_furthest_progress_and_the_lookahead():
    offsets = window_offsets(30, DT, 0.5)
    assert offsets[0] < 0.0
    assert offsets[-1] >= PROGRESS_MAX_SPEED * 30 * DT + 0.5
    np.testing.assert_allclose(np.diff(offsets), WINDOW_DS, atol=1e-5)


@pytest.mark.unit
def test_path_window_is_clipped_at_the_start_and_continues_past_the_end():
    path = straight_path(length=5.0, n_points=501)
    offsets = jnp.arange(-1.0, 2.01, 0.5)
    start = np.asarray(path_window(path, jnp.float32(0.2), offsets))
    np.testing.assert_allclose(start[:2, 0], 0.0, atol=1e-5)  # clipped at the start
    np.testing.assert_allclose(start[:2, 3], -0.2, atol=1e-5)
    end = np.asarray(path_window(path, jnp.float32(4.0), offsets))
    np.testing.assert_allclose(end[:, 0], 4.0 + np.asarray(offsets), atol=1e-4)
    np.testing.assert_allclose(end[:, 2], 1.0, atol=1e-5)
    np.testing.assert_allclose(end[:, 3], offsets, atol=1e-5)


@pytest.mark.unit
def test_update_returns_a_finite_plan_and_action(params, model):  # noqa: ANN001
    path = straight_path()
    lo, hi = action_limits(model)
    hover = jnp.array([0.0, 0.0, 0.0, hover_thrust(model)])
    fc = feedback_config(params.pd)
    update = jax.jit(
        lambda *args: pd_mpcc_update(
            *args,
            drone_radius=jnp.float32(0.086),
            gate_margin=jnp.float32(0.02),
            obstacle_radius=jnp.float32(0.015),
            cost_fn=mpcc_pp_cost,
            limits=NO_LIMITS,
            params=model,
            fc=fc,
            lo=lo,
            hi=hi,
            U_hover=jnp.tile(hover, (params.horizon, 1)),
            offsets=jnp.asarray(window_offsets(params.horizon, DT, fc.lookahead)),
            path_reach=(2, 4),
            n_lookahead=10,
            dt=DT,
            disc=discretize(model, np.full(params.horizon, DT)),
            n_samples=64,
            sigma=params.sampling.sigma,
            sigma_dv_theta=params.sampling.sigma_dv_theta,
            target_ess=0.1,
            collision_weights={
                "w_obs": 1.0,
                "obstacle_sigma": 0.1,
                "w_crash": 100.0,
                "w_gate_pass": 10.0,
            },
        )
    )
    x0 = jnp.zeros(13).at[:3].set(jnp.array([0.0, 0.0, 1.0])).at[12].set(hover_thrust(model))
    result = update(
        jax.random.key(0),
        x0,
        jnp.float32(0.0),
        jnp.float32(0.0),
        jnp.zeros((params.horizon, 4)),
        jnp.zeros(params.horizon),
        hover,
        path,
        jnp.full(len(path.positions), 100.0),
        FAR_GATE,
        jnp.zeros(1, dtype=bool),
        jnp.array([[50.0, 50.0, 1.0]]),
        jnp.zeros(1),
        jnp.array([[-3.0, -3.0, 0.0], [30.0, 3.0, 2.5]]),
        FAR_GATE,
        jnp.ones(1, dtype=bool),
        {
            "weights": weights_dict(params.weights),
            "half_width": jnp.full(len(path.positions), 0.4),
            "gates_pos": FAR_GATE[:, :3],
            "gates_revealed": jnp.zeros(1, dtype=bool),
            "slow_radius": 1.0,
        },
    )
    assert result.D.shape == (params.horizon, 4)
    assert result.dv_theta.shape == (params.horizon,)
    assert result.theta.shape == result.v_theta.shape == (params.horizon + 1,)
    assert result.mean_path.shape == (params.horizon + 1, 3)
    assert np.all(np.isfinite(result.action))
    assert np.all(np.asarray(result.action) >= np.asarray(lo) - 1e-6)
    assert np.all(np.asarray(result.action) <= np.asarray(hi) + 1e-6)
    # The progress and the plan's drone move forward along the path
    assert float(result.theta[-1]) > 0.0
    assert float(result.mean_path[-1, 0]) > 0.0
