from pathlib import Path

import numpy as np
import pytest

from lsy_drone_racing.control.attitude_mppi_mpcc_pmm import default_params as pmm_default_params
from lsy_drone_racing.control.attitude_mppi_mpcc_pp import default_params as pp_default_params
from lsy_drone_racing.control.attitude_mppi_mpcc_pp_spline_tuned import (
    PARAMS_FILE as PP_SPLINE_FILE,
)
from lsy_drone_racing.control.gate_progress.controller import load_gate_progress_params
from lsy_drone_racing.control.gate_progress.noref_controller import load_noref_params
from lsy_drone_racing.control.mpcc.config import CONFIG_DIR, MPCCPPParams, load_params
from lsy_drone_racing.tuning.search_space import (
    MPCC_PMM_SPACE,
    MPCC_PP_SPACE,
    SEARCH_SPACES,
    SearchSpace,
    pp_spline_space,
)

SPACES = list(SEARCH_SPACES.values())


@pytest.mark.unit
@pytest.mark.parametrize("space", SPACES)
def test_unit_cube_corners_map_to_range_ends(space: SearchSpace):
    low = space.unit_to_values(np.zeros(space.dim))
    high = space.unit_to_values(np.ones(space.dim))
    for bound in space.bounds:
        assert low[bound.name] == pytest.approx(bound.low)
        assert high[bound.name] == pytest.approx(bound.high)


@pytest.mark.unit
@pytest.mark.parametrize("space", SPACES)
def test_cube_center_maps_to_geometric_or_arithmetic_mean(space: SearchSpace):
    center = space.unit_to_values(np.full(space.dim, 0.5))
    for bound in space.bounds:
        if bound.log:
            expected = np.sqrt(bound.low * bound.high)
        else:
            expected = 0.5 * (bound.low + bound.high)
        assert center[bound.name] == pytest.approx(expected)


@pytest.mark.unit
@pytest.mark.parametrize("space", SPACES)
def test_defaults_lie_inside_the_ranges(space: SearchSpace):
    x = space.values_to_unit(space.default_values())
    assert np.all((x >= 0.0) & (x <= 1.0))


@pytest.mark.unit
def test_mpcc_pp_defaults_round_trip_to_todays_parameters():
    space = MPCC_PP_SPACE
    overrides = space.to_overrides(
        space.unit_to_values(space.values_to_unit(space.default_values()))
    )
    params, defaults = pp_default_params(overrides), pp_default_params()
    for name in ("q_lag", "q_contour_h", "q_contour_v", "q_rates_rp", "mu", "r_v_theta"):
        assert getattr(params.weights, name) == pytest.approx(getattr(defaults.weights, name))
    assert params.weights.r_v_theta_unrevealed == pytest.approx(
        defaults.weights.r_v_theta_unrevealed, abs=1e-9
    )
    np.testing.assert_allclose(params.weights.r_du, defaults.weights.r_du, rtol=1e-6)
    for name in ("w_obs", "w_crash", "w_gate_pass"):
        assert getattr(params.collision, name) == pytest.approx(getattr(defaults.collision, name))
    assert params.horizon == defaults.horizon
    assert params.sampling.n_samples == defaults.sampling.n_samples
    for name in ("sigma_roll_pitch", "sigma_thrust", "sigma_dv_theta", "target_ess"):
        assert getattr(params.sampling, name) == pytest.approx(getattr(defaults.sampling, name))
    # The tunnel's half-width is not tuned
    assert "tunnel_w_nominal" not in overrides
    assert params.tunnel_w_nominal == defaults.tunnel_w_nominal


@pytest.mark.unit
def test_speeds_set_progress_speed_weights():
    values = MPCC_PP_SPACE.default_values() | {"mu": 60.0, "v_pref": 15.0, "v_slow": 3.0}
    overrides = MPCC_PP_SPACE.to_overrides(values)
    r_v_theta = overrides["r_v_theta"]
    assert r_v_theta == pytest.approx(60.0 / (2 * 15.0))
    # Preferred speed near an unrevealed gate: mu / (2 * (r_v_theta + r_v_theta_unrevealed))
    assert 60.0 / (2 * (r_v_theta + overrides["r_v_theta_unrevealed"])) == pytest.approx(3.0)


@pytest.mark.unit
def test_slow_speed_above_preferred_speed_gives_no_extra_weight():
    values = MPCC_PP_SPACE.default_values() | {"v_pref": 3.0, "v_slow": 5.0}
    assert MPCC_PP_SPACE.to_overrides(values)["r_v_theta_unrevealed"] == 0.0


@pytest.mark.unit
def test_mpcc_pmm_defaults_round_trip_to_the_controllers_parameters():
    space = MPCC_PMM_SPACE
    overrides = space.to_overrides(
        space.unit_to_values(space.values_to_unit(space.default_values()))
    )
    params = pmm_default_params(overrides)
    defaults = pmm_default_params()
    for name in ("q_nom", "q_wp", "q_lag", "mu"):
        assert getattr(params.weights, name) == pytest.approx(getattr(defaults.weights, name))
    np.testing.assert_allclose(params.weights.r_du, defaults.weights.r_du)
    assert params.a_lat == pytest.approx(defaults.a_lat)
    assert params.a_brake == pytest.approx(defaults.a_brake)
    assert params.limits.v_slow == pytest.approx(defaults.limits.v_slow)
    assert params.collision.w_crash == pytest.approx(defaults.collision.w_crash)


@pytest.mark.unit
def test_pp_spline_space_searches_mpcc_pp_without_horizon_with_wider_noise():
    space = SEARCH_SPACES["pp_spline"]
    names = [bound.name for bound in space.bounds]
    assert len(names) == 17 and "horizon" not in names
    bounds = {bound.name: (bound.low, bound.high, bound.log) for bound in space.bounds}
    assert bounds["sigma_roll_pitch"] == (0.15, 1.0, False)
    assert bounds["sigma_thrust"] == (0.05, 0.4, False)
    assert bounds["target_ess"] == (0.01, 0.15, True)
    assert "horizon" not in space.to_overrides(space.default_values())


@pytest.mark.unit
def test_pp_spline_r_du_scale_multiplies_the_starts_command_change_weights():
    space = SEARCH_SPACES["pp_spline"]
    r_du = load_params(MPCCPPParams, PP_SPLINE_FILE).weights.r_du
    values = space.default_values()
    assert values["r_du_scale"] == 1.0
    np.testing.assert_allclose(space.to_overrides(values)["r_du"], r_du)
    doubled = space.to_overrides(values | {"r_du_scale": 2.0})["r_du"]
    np.testing.assert_allclose(doubled, 2 * np.asarray(r_du))


@pytest.mark.unit
def test_pp_spline_space_starts_from_another_file(tmp_path: Path):
    text = PP_SPLINE_FILE.read_text()
    text = text.replace("sigma_roll_pitch = 0.8697830225063878", "sigma_roll_pitch = 0.3")
    text = text.replace("q_lag = 587.4234928198085", "q_lag = 500.0")
    assert "sigma_roll_pitch = 0.3 " in text and "q_lag = 500.0 " in text
    start_file = tmp_path / "start.toml"
    start_file.write_text(text)
    space = SEARCH_SPACES["pp_spline"].with_start(start_file)
    values = space.default_values()
    assert values["sigma_roll_pitch"] == 0.3 and values["q_lag"] == 500.0
    # The candidates override the controller's own file and reproduce the start
    overrides = space.to_overrides(values)
    params = load_params(MPCCPPParams, PP_SPLINE_FILE, overrides)
    assert params == load_params(MPCCPPParams, start_file)


@pytest.mark.unit
def test_pp_spline_start_must_not_change_unsearched_parameters(tmp_path: Path):
    text = PP_SPLINE_FILE.read_text()
    text = text.replace("tunnel_w_nominal = 0.4", "tunnel_w_nominal = 0.5")
    start_file = tmp_path / "start.toml"
    start_file.write_text(text)
    with pytest.raises(ValueError, match="not searched"):
        pp_spline_space(start_file)


def gp_params_round_trip(name: str) -> tuple:
    """Parameters from the round trip of a gp search space's defaults, and the file's ones."""
    space = SEARCH_SPACES[name]
    overrides = space.to_overrides(
        space.unit_to_values(space.values_to_unit(space.default_values()))
    )
    path = CONFIG_DIR / f"attitude_{name}.toml"
    return overrides, load_gate_progress_params(path, overrides), load_gate_progress_params(path)


@pytest.mark.unit
@pytest.mark.parametrize("name", ["gp_linear", "gp_rational"])
def test_gp_defaults_round_trip_to_the_controllers_parameters(name: str):
    overrides, params, defaults = gp_params_round_trip(name)
    # The tracking weights and the sparse gate pass reward are not overridden
    assert not {"q_lag", "q_contour_h", "q_contour_v", "w_gate_pass"} & overrides.keys()
    assert params.w_gate_progress == pytest.approx(defaults.w_gate_progress)
    assert params.tracking_scale == pytest.approx(defaults.tracking_scale)
    for weight in ("q_rates_rp", "mu", "r_v_theta"):
        assert getattr(params.weights, weight) == pytest.approx(getattr(defaults.weights, weight))
    assert params.collision.w_crash == pytest.approx(defaults.collision.w_crash)
    assert params.horizon == defaults.horizon
    assert params.sampling.target_ess == pytest.approx(defaults.sampling.target_ess)


@pytest.mark.unit
@pytest.mark.parametrize("name", ["gp_pp_linear", "gp_pp_rational", "gp_pp_gauss_rescaled"])
def test_gp_pp_defaults_round_trip_to_the_controllers_parameters(name: str):
    overrides, params, defaults = gp_params_round_trip(name)
    # The tracking weights are tuned directly, the sparse gate pass reward stays off
    assert {"q_lag", "q_contour_h", "q_contour_v"} <= overrides.keys()
    assert "w_gate_pass" not in overrides and "tracking_scale" not in overrides
    assert params.w_gate_progress == pytest.approx(defaults.w_gate_progress)
    for weight in ("q_lag", "q_contour_h", "q_contour_v", "q_rates_rp", "mu", "r_v_theta"):
        assert getattr(params.weights, weight) == pytest.approx(getattr(defaults.weights, weight))
    assert params.weights.r_v_theta_unrevealed == pytest.approx(
        defaults.weights.r_v_theta_unrevealed, abs=1e-9
    )
    assert params.collision.w_gate_pass == 0.0
    assert params.horizon == defaults.horizon
    assert params.sampling.sigma_dv_theta == pytest.approx(defaults.sampling.sigma_dv_theta)


@pytest.mark.unit
@pytest.mark.parametrize(
    "name", ["gp_noref_linear", "gp_noref_rational", "gp_noref_gauss_rescaled"]
)
def test_gp_noref_defaults_round_trip_to_the_controllers_parameters(name: str):
    space = SEARCH_SPACES[name]
    overrides = space.to_overrides(
        space.unit_to_values(space.values_to_unit(space.default_values()))
    )
    path = CONFIG_DIR / f"attitude_{name}.toml"
    params, defaults = load_noref_params(path, overrides), load_noref_params(path)
    assert params.w_gate_progress == pytest.approx(defaults.w_gate_progress)
    assert params.collision.w_crash == pytest.approx(defaults.collision.w_crash)
    assert params.collision.w_obs == pytest.approx(defaults.collision.w_obs)
    assert params.weights.q_rates_rp == pytest.approx(defaults.weights.q_rates_rp)
    np.testing.assert_allclose(params.weights.r_du, defaults.weights.r_du)
    assert params.horizon == defaults.horizon
    assert params.sampling.sigma_roll_pitch == pytest.approx(defaults.sampling.sigma_roll_pitch)
    assert params.sampling.sigma_thrust == pytest.approx(defaults.sampling.sigma_thrust)
    assert params.sampling.target_ess == pytest.approx(defaults.sampling.target_ess)
