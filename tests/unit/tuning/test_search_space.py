from dataclasses import asdict

import numpy as np
import pytest

from lsy_drone_racing.control.attitude_gp_linear import TUNED_OVERRIDES as GP_LINEAR_OVERRIDES
from lsy_drone_racing.control.attitude_gp_pp_gauss_rescaled import (
    TUNED_OVERRIDES as GP_PP_GAUSS_RESCALED_OVERRIDES,
)
from lsy_drone_racing.control.attitude_gp_pp_linear import TUNED_OVERRIDES as GP_PP_LINEAR_OVERRIDES
from lsy_drone_racing.control.attitude_gp_pp_rational import (
    TUNED_OVERRIDES as GP_PP_RATIONAL_OVERRIDES,
)
from lsy_drone_racing.control.attitude_gp_rational import TUNED_OVERRIDES as GP_RATIONAL_OVERRIDES
from lsy_drone_racing.control.attitude_mppi_mpcc_pmm import default_params as pmm_default_params
from lsy_drone_racing.control.gate_progress.objective import BARE_TRACKING_SCALE, GateProgressParams
from lsy_drone_racing.control.mpcc.cost_pp import MPCCPPParams
from lsy_drone_racing.tuning.search_space import (
    GP_CAUCHY_SPACE,
    GP_LINEAR_SPACE,
    GP_RATIONAL_SPACE,
    MPCC_PMM_SPACE,
    MPCC_PP_SPACE,
    SEARCH_SPACES,
    SearchSpace,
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
    params, defaults = MPCCPPParams.from_overrides(overrides), MPCCPPParams()
    for name in ("q_lag", "q_contour_h", "q_contour_v", "q_rates_rp", "mu", "r_v_theta"):
        assert params.weights[name] == pytest.approx(defaults.weights[name])
    assert params.weights["r_v_theta_unrevealed"] == pytest.approx(
        defaults.weights["r_v_theta_unrevealed"], abs=1e-9
    )
    np.testing.assert_allclose(params.weights["r_du"], defaults.weights["r_du"], rtol=1e-6)
    for name in ("w_obs", "w_crash", "w_gate_pass"):
        assert params.collision_weights[name] == pytest.approx(defaults.collision_weights[name])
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
        assert params.weights[name] == pytest.approx(defaults.weights[name])
    np.testing.assert_allclose(params.weights["r_du"], defaults.weights["r_du"])
    assert params.a_lat == pytest.approx(defaults.a_lat)
    assert params.a_brake == pytest.approx(defaults.a_brake)
    assert params.limits.v_slow == pytest.approx(defaults.limits.v_slow)
    assert params.collision_weights["w_crash"] == pytest.approx(
        defaults.collision_weights["w_crash"]
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    ("space", "tuned_overrides", "shape"),
    [
        (GP_LINEAR_SPACE, GP_LINEAR_OVERRIDES, "linear"),
        (GP_RATIONAL_SPACE, GP_RATIONAL_OVERRIDES, "rational"),
    ],
)
def test_gp_defaults_round_trip_to_the_controllers_tuned_defaults(
    space: SearchSpace, tuned_overrides: dict, shape: str
):
    overrides = space.to_overrides(
        space.unit_to_values(space.values_to_unit(space.default_values()))
    )
    # The tracking weights and the sparse gate pass reward are not overridden
    assert not {"q_lag", "q_contour_h", "q_contour_v", "w_gate_pass"} & overrides.keys()
    params = GateProgressParams.from_overrides(overrides, shape, 1.0)
    defaults = GateProgressParams.from_overrides(tuned_overrides, shape, BARE_TRACKING_SCALE)
    assert params.w_gate_progress == pytest.approx(defaults.w_gate_progress)
    assert params.tracking_scale == pytest.approx(defaults.tracking_scale)
    for name in ("q_lag", "q_contour_h", "q_contour_v", "q_rates_rp", "mu", "r_v_theta"):
        assert params.pp.weights[name] == pytest.approx(defaults.pp.weights[name])
    assert params.pp.collision_weights == pytest.approx(defaults.pp.collision_weights)
    assert params.pp.horizon == defaults.pp.horizon
    assert asdict(params.pp.sampling) == pytest.approx(asdict(defaults.pp.sampling))


@pytest.mark.unit
@pytest.mark.parametrize(
    ("name", "tuned_overrides"),
    [
        ("gp_pp_linear", GP_PP_LINEAR_OVERRIDES),
        ("gp_pp_rational", GP_PP_RATIONAL_OVERRIDES),
        ("gp_pp_gauss_rescaled", GP_PP_GAUSS_RESCALED_OVERRIDES),
    ],
)
def test_gp_pp_defaults_round_trip_to_the_controllers_tuned_defaults(
    name: str, tuned_overrides: dict
):
    space = SEARCH_SPACES[name]
    overrides = space.to_overrides(
        space.unit_to_values(space.values_to_unit(space.default_values()))
    )
    # The tracking weights are tuned directly, the sparse gate pass reward stays off
    assert {"q_lag", "q_contour_h", "q_contour_v"} <= overrides.keys()
    assert "w_gate_pass" not in overrides and "tracking_scale" not in overrides
    shape = name.removeprefix("gp_pp_")
    params = GateProgressParams.from_overrides(overrides, shape, 1.0)
    defaults = GateProgressParams.from_overrides(tuned_overrides, shape, 1.0)
    assert params.w_gate_progress == pytest.approx(defaults.w_gate_progress)
    for weight, value in defaults.pp.weights.items():
        np.testing.assert_allclose(params.pp.weights[weight], value, rtol=1e-6, err_msg=weight)
    assert params.pp.collision_weights == pytest.approx(defaults.pp.collision_weights)
    assert params.pp.collision_weights["w_gate_pass"] == 0.0
    assert params.pp.horizon == defaults.pp.horizon
    assert asdict(params.pp.sampling) == pytest.approx(asdict(defaults.pp.sampling))


@pytest.mark.unit
def test_gp_cauchy_defaults_round_trip_with_the_shape_sharpness():
    space = GP_CAUCHY_SPACE
    overrides = space.to_overrides(
        space.unit_to_values(space.values_to_unit(space.default_values()))
    )
    params = GateProgressParams.from_overrides(overrides, "cauchy", 1.0)
    defaults = GateProgressParams.from_overrides({}, "cauchy", BARE_TRACKING_SCALE)
    assert params.shape_a == pytest.approx(defaults.shape_a)
    assert params.w_gate_progress == pytest.approx(defaults.w_gate_progress)
    assert params.tracking_scale == pytest.approx(defaults.tracking_scale)
    assert params.pp.weights["mu"] == pytest.approx(defaults.pp.weights["mu"])
