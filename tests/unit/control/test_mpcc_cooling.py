from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from lsy_drone_racing.control.mpcc.cooling import (
    GAMMA_MIN,
    CoolingSchedule,
    cooling_factor,
    critical_entropy,
    normalized_entropy,
)

M = 4096


def weights_with_entropy(n_equal: int) -> jnp.ndarray:
    """Weights spread equally over n_equal of M samples, with normalized entropy log(n) / log(M)."""
    return jnp.zeros(M).at[:n_equal].set(1.0 / n_equal)


@pytest.mark.unit
def test_normalized_entropy_is_one_for_uniform_and_zero_for_one_hot():
    np.testing.assert_allclose(normalized_entropy(jnp.full(M, 1.0 / M)), 1.0, rtol=1e-5)
    np.testing.assert_allclose(normalized_entropy(jnp.zeros(M).at[7].set(1.0)), 0.0, atol=1e-6)
    np.testing.assert_allclose(
        normalized_entropy(weights_with_entropy(64)), np.log(64) / np.log(M), rtol=1e-5
    )


@pytest.mark.unit
def test_critical_entropy_matches_the_papers_example():
    # rho = 10 %, eps = 0.5 gives H_c = 4.57 (ITAC, Section VI-A)
    assert critical_entropy(0.1, 0.5) == pytest.approx(4.57, abs=0.01)


@pytest.mark.unit
@pytest.mark.parametrize("mode", ["adaptive", "fixed_lambda"])
def test_modes_without_cooling_keep_lambda(mode: str):
    schedule = CoolingSchedule(n_iterations=4, mode=mode, nu=0.5)
    assert cooling_factor(weights_with_entropy(64), schedule) == 1.0
    assert not schedule.cools


@pytest.mark.unit
def test_geometric_cooling_is_nu_squared():
    schedule = CoolingSchedule(n_iterations=4, mode="geometric", nu=0.8)
    assert cooling_factor(weights_with_entropy(64), schedule) == pytest.approx(0.64)


@pytest.mark.unit
def test_itac_follows_the_base_schedule_above_and_protects_below_the_critical_entropy():
    nu = 0.9
    schedule = CoolingSchedule(n_iterations=4, mode="itac", nu=nu, kappa=200.0, protect=0.9)
    high = weights_with_entropy(2048)  # normalized entropy 0.92, far above H_c / log(M) = 0.55
    low = weights_with_entropy(4)  # normalized entropy 0.17
    h_high = float(normalized_entropy(high))
    assert cooling_factor(high, schedule) == pytest.approx(nu**2 * (1 - h_high), rel=1e-3)
    assert cooling_factor(low, schedule) == pytest.approx(0.9 * nu**2, rel=1e-3)


@pytest.mark.unit
def test_itac_factor_stays_positive_for_uniform_weights():
    schedule = CoolingSchedule(n_iterations=4, mode="itac", nu=0.9)
    assert cooling_factor(jnp.full(M, 1.0 / M), schedule) >= GAMMA_MIN


@pytest.mark.unit
def test_schedule_rejects_unknown_modes_and_zero_iterations():
    with pytest.raises(ValueError, match="cooling mode"):
        CoolingSchedule(mode="exponential")
    with pytest.raises(ValueError, match="n_iterations"):
        CoolingSchedule(n_iterations=0)
