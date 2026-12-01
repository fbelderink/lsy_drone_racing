import jax.numpy as jnp
import numpy as np
import pytest

from lsy_drone_racing.control.gate_progress.objective import BARE_TRACKING_SCALE, GateProgressParams
from lsy_drone_racing.control.gate_progress.progress import (
    accumulated_gate_progress,
    segment_starts,
)
from lsy_drone_racing.control.gate_progress.shape import (
    SHAPES,
    cauchy_shape,
    clipped_rational_shape,
    gaussian_shape,
    linear_shape,
    rational_shape,
    rescaled_gaussian_shape,
)
from lsy_drone_racing.control.mpcc.cost_pp import MPCC_PP_WEIGHTS, MPCCPPParams

# Two gates facing +x: the next one at x = 0, the one after it at x = 2. The drone started at x = -2
TWO_GATES = jnp.array([[0.0, 0.0, 1.0, 1.0, 0.0, 0.0], [2.0, 0.0, 1.0, 1.0, 0.0, 0.0]])
STARTS = jnp.array([[-2.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
BOTH_ACTIVE = jnp.array([True, True])


def line(start: list[float], end: list[float], n: int) -> jnp.ndarray:
    """Positions evenly spaced from start to end with shape (n, 3)."""
    return jnp.linspace(jnp.array(start), jnp.array(end), n)


def progress(
    pos: jnp.ndarray, active: jnp.ndarray = BOTH_ACTIVE, shape: str = "linear"
) -> jnp.ndarray:
    """Accumulated gate progress on TWO_GATES with sharpness 3."""
    return accumulated_gate_progress(pos, TWO_GATES, active, STARTS, SHAPES[shape], 3.0)


@pytest.mark.unit
def test_shapes_are_one_at_the_gate_and_known_at_the_previous_gate():
    r = jnp.array([0.0, 1.0])
    np.testing.assert_allclose(linear_shape(r, 0.0), [1.0, 0.0])
    np.testing.assert_allclose(cauchy_shape(r, 3.0), [1.0, 0.1], rtol=1e-6)
    np.testing.assert_allclose(gaussian_shape(r, 2.0), [1.0, np.exp(-4.0)], rtol=1e-6)


@pytest.mark.unit
def test_rational_shape_is_the_rescaled_cauchy_shape_and_clipping_keeps_it_nonnegative():
    r = jnp.array([0.0, 0.5, 1.0, 2.0])
    np.testing.assert_allclose(rational_shape(r, 0.0), [1.0, 0.6, 0.0, -0.6], atol=1e-6)
    # Cauchy with a = 1 rescaled from [1/2, 1] to [0, 1]
    np.testing.assert_allclose(rational_shape(r, 0.0), 2 * cauchy_shape(r, 1.0) - 1, atol=1e-6)
    np.testing.assert_allclose(clipped_rational_shape(r, 0.0), [1.0, 0.6, 0.0, 0.0], atol=1e-6)


@pytest.mark.unit
def test_rescaled_gaussian_shape_is_zero_at_the_previous_gate_and_negative_beyond():
    r = jnp.array([0.0, 1.0, 1e3])
    at_previous_gate = np.exp(-1.0)
    expected = [1.0, 0.0, -at_previous_gate / (1.0 - at_previous_gate)]
    np.testing.assert_allclose(rescaled_gaussian_shape(r, 0.0), expected, atol=1e-6)


@pytest.mark.unit
def test_progress_counts_the_pass_and_is_continuous_for_the_linear_shape():
    # From the start through the first gate to the second gate's center, in steps of 0.1 m
    pos = line([-2.0, 0.0, 1.0], [2.0, 0.0, 1.0], 41)
    g = progress(pos)
    np.testing.assert_allclose(g[0], 0.0, atol=1e-6)
    np.testing.assert_allclose(g[10], 0.5, atol=1e-6)
    # Step 20 lies on the first gate's plane: the crossing is between steps 19 and 20, so step 20
    # holds the pass and is measured towards the second gate
    np.testing.assert_allclose(g[20], 1.0, atol=1e-6)
    np.testing.assert_allclose(g[19], 0.95, atol=1e-6)
    np.testing.assert_allclose(g[40], 2.0, atol=1e-6)
    # The second gate's center lies on its plane, so it is not passed yet; h is 1 there
    assert np.all(np.diff(np.asarray(g)) > 0)
    np.testing.assert_allclose(np.diff(np.asarray(g)), 0.05, atol=1e-5)


@pytest.mark.unit
def test_progress_jumps_up_at_the_pass_for_the_cauchy_shape():
    pos = line([-2.0, 0.0, 1.0], [2.0, 0.0, 1.0], 41)
    g = np.asarray(progress(pos, shape="cauchy"))
    # Just after the pass, the drone is about a whole segment from the second gate: h ~ 0.1
    assert g[20] == pytest.approx(1.1, abs=1e-6)
    assert np.all(np.diff(g) > 0)


@pytest.mark.unit
def test_crossing_outside_the_opening_does_not_count():
    beside = line([-1.0, 0.5, 1.0], [1.0, 0.5, 1.0], 11)
    g = np.asarray(progress(beside))
    # Still measured towards the first gate after the crossing, without a +1
    assert np.all(g < 1.0)


@pytest.mark.unit
def test_second_gate_counts_only_after_the_first():
    # Crosses the second gate's plane through its opening without passing the first gate
    second_only = line([1.5, 0.0, 1.0], [2.5, 0.0, 1.0], 11)
    assert np.all(np.asarray(progress(second_only)) < 1.0)


@pytest.mark.unit
def test_inactive_next_gate_gives_no_shape_after_the_last_pass():
    pos = line([-1.0, 0.0, 1.0], [1.0, 0.0, 1.0], 11)
    g = np.asarray(progress(pos, active=jnp.array([True, False])))
    np.testing.assert_allclose(g[5:], 1.0, atol=1e-6)


@pytest.mark.unit
def test_segment_starts_begin_at_the_start_or_the_last_passed_gate():
    obs = {
        "gates_pos": np.array([[0.0, 0.0, 1.0], [2.0, 0.0, 1.0], [4.0, 0.0, 1.0]]),
        "gate_sequence": np.array([0, 1, 2]),
        "n_gates_passed": 0,
    }
    start = np.array([-2.0, 0.0, 1.0])
    centers = obs["gates_pos"][:2]
    np.testing.assert_allclose(segment_starts(obs, start, centers), [start, centers[0]])
    obs["n_gates_passed"] = 1
    centers = obs["gates_pos"][1:]
    np.testing.assert_allclose(segment_starts(obs, start, centers), obs["gates_pos"][:2])


@pytest.mark.unit
def test_params_scale_tracking_weights_and_turn_off_the_sparse_pass_reward():
    params = GateProgressParams.from_overrides({"shape_b": 5.0}, "gauss", BARE_TRACKING_SCALE)
    for name in ("q_lag", "q_contour_h", "q_contour_v"):
        assert params.pp.weights[name] == pytest.approx(0.1 * MPCC_PP_WEIGHTS[name])
    assert params.pp.weights["mu"] == MPCC_PP_WEIGHTS["mu"]
    assert params.pp.collision_weights["w_gate_pass"] == 0.0
    assert params.shape_param == 5.0
    # A scale of 1 keeps the MPCC++ weights exactly
    full = GateProgressParams.from_overrides({}, "linear", 1.0)
    assert full.pp.weights["q_lag"] == MPCCPPParams().weights["q_lag"]
    # The scale can be overridden by name too
    no_tracking = GateProgressParams.from_overrides({"tracking_scale": 0.0}, "linear", 1.0)
    assert no_tracking.pp.weights["q_lag"] == 0.0


@pytest.mark.unit
def test_params_reject_unknown_names():
    with pytest.raises(KeyError, match="square"):
        GateProgressParams.from_overrides({}, "square", 1.0)
    with pytest.raises(KeyError, match="foo"):
        GateProgressParams.from_overrides({"foo": 1.0}, "linear", 1.0)
