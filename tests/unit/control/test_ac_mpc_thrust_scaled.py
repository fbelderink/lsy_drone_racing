from __future__ import annotations

import numpy as np
import pytest

from lsy_drone_racing.control.attitude_ac_mpc_thrust_scaled import scale_thrust, thrust_scale


@pytest.mark.unit
def test_scale_thrust_changes_only_thrust():
    action = np.array([0.1, -0.2, 0.3, 0.4], dtype=np.float32)
    scaled = scale_thrust(action, 0.5)
    np.testing.assert_allclose(scaled, [0.1, -0.2, 0.3, 0.2])
    np.testing.assert_allclose(action, [0.1, -0.2, 0.3, 0.4])  # Input not modified


@pytest.mark.unit
def test_thrust_scale_from_environment(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("AC_MPC_THRUST_SCALE", raising=False)
    assert thrust_scale() == 1.0
    monkeypatch.setenv("AC_MPC_THRUST_SCALE", "0.8")
    assert thrust_scale() == 0.8


@pytest.mark.unit
@pytest.mark.parametrize("value", ["0", "-0.5"])
def test_thrust_scale_rejects_non_positive(monkeypatch: pytest.MonkeyPatch, value: str):
    monkeypatch.setenv("AC_MPC_THRUST_SCALE", value)
    with pytest.raises(ValueError, match="positive"):
        thrust_scale()
