import pytest

from lsy_drone_racing.control.attitude_mppi_mpcc_pp import PARAMS_FILE, default_params
from lsy_drone_racing.control.mpcc.config import MPCCPPParams, load_params


@pytest.mark.unit
def test_no_overrides_loads_the_toml_file():
    params = default_params()
    assert params == load_params(MPCCPPParams, PARAMS_FILE)
    assert params.horizon == 31
    assert params.tunnel_w_nominal == 0.4
    assert params.weights.r_du == [1.3038835970836016] * 4


@pytest.mark.unit
def test_override_replaces_only_its_key():
    defaults = default_params()
    params = default_params(
        {
            "mu": 80.0,
            "r_du": [2.0, 2.0, 2.0, 2.0],
            "tunnel_w_nominal": 0.5,
            "w_obs": 300.0,
            "w_crash": 1000.0,
        }
    )
    assert params.weights.mu == 80.0
    assert params.weights.r_du == [2.0, 2.0, 2.0, 2.0]
    assert params.weights.q_lag == defaults.weights.q_lag
    assert params.tunnel_w_nominal == 0.5
    assert params.collision.w_obs == 300.0
    assert params.collision.w_crash == 1000.0
    assert params.collision.obstacle_sigma == defaults.collision.obstacle_sigma


@pytest.mark.unit
def test_unknown_override_raises():
    with pytest.raises(KeyError, match="not_a_parameter"):
        default_params({"not_a_parameter": 30})


@pytest.mark.unit
def test_horizon_and_sampling_overrides_round_counts():
    params = default_params(
        {"horizon": 36.6, "n_samples": 3000.4, "sigma_roll_pitch": 0.5, "target_ess": 0.1}
    )
    assert params.horizon == 37
    assert params.sampling.n_samples == 3000
    assert params.sampling.sigma_roll_pitch == 0.5
    assert params.sampling.target_ess == 0.1
    assert params.sampling.sigma_thrust == default_params().sampling.sigma_thrust
