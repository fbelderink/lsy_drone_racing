import jax.numpy as jnp
import numpy as np
import pytest

from lsy_drone_racing.control.mppi.corridor import (
    CorridorParams,
    corridor_barrier,
    corridor_cost,
    corridor_frame,
    half_width_profile,
)


@pytest.mark.unit
def test_half_width_narrows_at_gates():
    params = CorridorParams()
    w_gate = 0.1
    s = np.array([0.0, 1.0, 2.0, 3.0])
    w = half_width_profile(s, np.array([1.0, 3.0]), w_gate, params)
    np.testing.assert_allclose(w[[1, 3]], w_gate, atol=1e-3)
    np.testing.assert_allclose(w[[0, 2]], params.w_nominal, atol=1e-3)


@pytest.mark.unit
def test_frame_is_horizontal_and_up_for_a_climbing_path():
    tangent = jnp.array([1.0, 0.0, 1.0]) / jnp.sqrt(2.0)
    n, b = corridor_frame(tangent)
    np.testing.assert_allclose(n, [0.0, 1.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(b, [-1.0, 0.0, 1.0] / np.sqrt(2.0), atol=1e-6)


@pytest.mark.unit
def test_barrier_is_low_inside_and_grows_outside():
    alpha = 100.0
    inside = corridor_barrier(jnp.array(0.0), jnp.array(0.0), jnp.array(0.2), alpha)
    on_wall = corridor_barrier(jnp.array(0.2), jnp.array(0.0), jnp.array(0.2), alpha)
    outside = corridor_barrier(jnp.array(0.0), jnp.array(-0.3), jnp.array(0.2), alpha)
    assert inside < 1e-6
    np.testing.assert_allclose(on_wall, np.log(2.0), atol=1e-6)
    np.testing.assert_allclose(outside, alpha * 0.1, rtol=1e-3)


@pytest.mark.unit
def test_corridor_cost_measures_offset_from_the_matched_point():
    # Straight path along x, half-width 0.1 m everywhere
    xs = jnp.arange(0.0, 1.0, 0.1)
    path_window = jnp.stack([xs, jnp.zeros_like(xs), jnp.ones_like(xs), xs], axis=-1)
    half_width = jnp.full(xs.shape, 0.1)
    nearest = jnp.array([2, 5])
    alpha = 100.0

    on_path = jnp.array([[0.0, 0.0, 1.0], [0.2, 0.0, 1.0], [0.5, 0.0, 1.0]])
    assert corridor_cost(on_path, path_window, half_width, nearest, alpha) < 1e-3

    # Second state 0.3 m to the side, 0.2 m beyond the wall; the along-path offset does not count
    off_path = jnp.array([[0.0, 0.0, 1.0], [0.25, 0.0, 1.0], [0.5, 0.3, 1.0]])
    cost = corridor_cost(off_path, path_window, half_width, nearest, alpha)
    np.testing.assert_allclose(cost, alpha * 0.2, rtol=1e-2)


@pytest.mark.unit
def test_frame_is_zero_for_a_zero_tangent():
    n, b = corridor_frame(jnp.zeros(3))
    assert jnp.all(jnp.isfinite(n)) and jnp.all(jnp.isfinite(b))
    np.testing.assert_allclose(n, 0.0)
