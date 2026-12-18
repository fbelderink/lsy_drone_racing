"""Tests of the prediction model of the MPPI controller (`mppi/dynamics.py`)."""

import numpy as np
import pytest
from crazyflow.dynamics import Dynamics, load_params

from lsy_drone_racing.control.mppi.dynamics import action_limits


@pytest.mark.unit
def test_action_limits_max_angle():
    """`max_angle` limits roll and pitch only, yaw and thrust keep their limits."""
    params = load_params(Dynamics.so_rpy_rotor_drag, "cf21B_500")
    lo, hi = (np.asarray(a) for a in action_limits(params))
    lo_cap, hi_cap = (np.asarray(a) for a in action_limits(params, 0.85))
    np.testing.assert_allclose(hi_cap[:2], 0.85)
    np.testing.assert_allclose(lo_cap[:2], -0.85)
    np.testing.assert_array_equal(lo_cap[2:], lo[2:])
    np.testing.assert_array_equal(hi_cap[2:], hi[2:])
