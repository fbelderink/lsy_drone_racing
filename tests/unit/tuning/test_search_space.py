import numpy as np
import pytest

from lsy_drone_racing.control.attitude_mppi_mpcc_pmm import default_params as pmm_default_params
from lsy_drone_racing.control.attitude_mppi_mpcc_pp import default_params as pp_default_params
from lsy_drone_racing.tuning.search_space import MPCC_PMM_SPACE, SEARCH_SPACES, SearchSpace

MPCC_PP_SPACE = SEARCH_SPACES["pp"]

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
def test_mpcc_pp_defaults_reproduce_the_controllers_file():
    space = MPCC_PP_SPACE
    overrides = space.to_overrides(
        space.unit_to_values(space.values_to_unit(space.default_values()))
    )
    params, expected = pp_default_params(overrides), pp_default_params()
    for name in ("q_lag", "q_contour_h", "q_contour_v", "q_rates_rp", "mu", "r_v_theta"):
        assert getattr(params.weights, name) == pytest.approx(getattr(expected.weights, name))
    assert params.weights.r_v_theta_unrevealed == pytest.approx(
        expected.weights.r_v_theta_unrevealed
    )
    np.testing.assert_allclose(params.weights.r_du, expected.weights.r_du, rtol=1e-6)
    assert params.a_lat == pytest.approx(expected.a_lat)
    assert params.a_brake == pytest.approx(expected.a_brake)
    for name in ("sigma_roll_pitch", "sigma_thrust", "sigma_dv_theta", "target_ess"):
        assert getattr(params.sampling, name) == pytest.approx(getattr(expected.sampling, name))
    assert params.collision == expected.collision
    assert params.horizon == expected.horizon
    assert params.tunnel_w_nominal == expected.tunnel_w_nominal


@pytest.mark.unit
def test_mpcc_pp_keeps_collision_weights_fixed():
    space = MPCC_PP_SPACE
    names = {bound.name for bound in space.bounds}
    assert len(names) == 13
    assert not names & {"w_obs", "w_crash", "w_gate_pass", "q_rates_rp", "horizon"}
    assert set(space.blocks["cost"]) | set(space.blocks["sampling"]) == names
    params = pp_default_params(space.to_overrides(space.unit_to_values(np.ones(space.dim))))
    collision = params.collision
    assert (collision.w_obs, collision.w_crash, collision.w_gate_pass) == (1000.0, 1000.0, 1000.0)
    assert collision.obstacle_sigma == 0.04
    assert (params.weights.w_tunnel, params.weights.alpha) == (1000.0, 100.0)


@pytest.mark.unit
def test_mpcc_pp_r_du_scale_multiplies_the_files_command_change_weights():
    values = MPCC_PP_SPACE.default_values()
    assert values["r_du_scale"] == 1.0
    base = MPCC_PP_SPACE.to_overrides(values)["r_du"]
    np.testing.assert_allclose(base, pp_default_params().weights.r_du)
    doubled = MPCC_PP_SPACE.to_overrides(values | {"r_du_scale": 2.0})["r_du"]
    np.testing.assert_allclose(doubled, 2 * np.asarray(base))


@pytest.mark.unit
def test_mpcc_pp_noise_penalties_follow_the_noise():
    values = MPCC_PP_SPACE.default_values()
    base = MPCC_PP_SPACE.to_overrides(values)
    rp = MPCC_PP_SPACE.to_overrides(values | {"sigma_roll_pitch": 2 * values["sigma_roll_pitch"]})
    np.testing.assert_allclose(rp["r_du"], np.asarray(base["r_du"]) * [0.25, 0.25, 1, 1])
    assert rp["q_rates_rp"] == pytest.approx(base["q_rates_rp"] / 4)
    thrust = MPCC_PP_SPACE.to_overrides(values | {"sigma_thrust": values["sigma_thrust"] / 2})
    np.testing.assert_allclose(thrust["r_du"], np.asarray(base["r_du"]) * [1, 1, 1, 4])
    assert thrust["q_rates_rp"] == pytest.approx(base["q_rates_rp"])


@pytest.mark.unit
def test_block_indices_follow_the_bounds_order():
    assert MPCC_PP_SPACE.block_indices("cost") == tuple(range(9))
    assert MPCC_PP_SPACE.block_indices("sampling") == tuple(range(9, 13))
    with pytest.raises(ValueError, match="no block"):
        MPCC_PP_SPACE.block_indices("other")
    with pytest.raises(ValueError, match="no block"):
        MPCC_PMM_SPACE.block_indices("cost")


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
