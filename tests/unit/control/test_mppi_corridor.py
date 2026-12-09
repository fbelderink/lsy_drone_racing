"""Tests of the corridor cost of the MPPI controller (`mppi/cost.py`)."""

import dataclasses
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from lsy_drone_racing.control.mid_level.path_tracker import PathTracker
from lsy_drone_racing.control.mppi.config import load_mppi_config
from lsy_drone_racing.control.mppi.cost import (
    CheckTimes,
    CostGeometry,
    corridor,
    corridor_cost,
    path_geometry,
    tracked_cost,
)
from lsy_drone_racing.control.utils.utils import GateGeometry

W_GATE = 0.11


@pytest.fixture(scope="module")
def cc():  # noqa: ANN201
    return dataclasses.replace(load_mppi_config().costs, tunnel_weight=10.0)


def _straight_window(n: int = 200, ds: float = 0.05) -> jnp.ndarray:
    """A straight path along x at 1 m height, from 0.5 m behind the drone's progress."""
    s = np.arange(n) * ds - 0.5
    return jnp.asarray(np.column_stack([s, np.zeros(n), np.ones(n), s]), dtype=jnp.float32)


def _tunnel(cc, gate_at: float = 3.0):  # noqa: ANN001, ANN202
    window = _straight_window()
    geom = path_geometry(window)
    gate_distance = jnp.abs(window[:, 3] - gate_at)
    return corridor(geom, gate_distance, W_GATE, cc)


@pytest.mark.unit
def test_tunnel_narrows_to_the_gate(cc):  # noqa: ANN001
    tunnel = _tunnel(cc)
    s = np.asarray(tunnel.geom.offsets)
    w = np.asarray(tunnel.half_width)
    assert w[np.argmin(np.abs(s - 3.0))] == pytest.approx(W_GATE, abs=1e-3)
    assert w[np.argmin(np.abs(s - 0.0))] == pytest.approx(cc.tunnel_width, abs=1e-3)
    # within 0.1 m of the gate it is still about the gate's width
    assert w[np.argmin(np.abs(s - 3.1))] == pytest.approx(W_GATE, abs=2e-3)


@pytest.mark.unit
def test_corridor_cost_is_low_inside_and_high_outside(cc):  # noqa: ANN001
    tunnel = _tunnel(cc)
    w = jnp.ones(1)

    def cost(x: float, y: float, z: float) -> float:
        pos = jnp.array([[x, y, z]])
        return float(corridor_cost(pos, jnp.array([x]), tunnel, cc, w))

    # 0.2 m to the side is inside away from the gate, outside at the gate
    assert cost(0.5, 0.2, 1.0) < 0.01
    assert cost(3.0, 0.2, 1.0) > 5.0
    # the tunnel is square: the same holds up and down
    assert cost(0.5, 0.0, 1.2) < 0.01
    assert cost(3.0, 0.0, 0.8) > 5.0
    # the offset along the path does not count
    assert cost(0.5, 0.0, 1.0) == pytest.approx(cost(0.52, 0.0, 1.0), abs=1e-6)


@pytest.mark.unit
def test_tracked_cost_adds_the_weighted_corridor_cost(cc):  # noqa: ANN001
    tunnel = _tunnel(cc)
    n = 5
    pos = jnp.column_stack([jnp.linspace(0.0, 3.0, n + 1), jnp.full(n + 1, 0.15), jnp.ones(n + 1)])
    path_s = pos[1:, 0]
    dt = jnp.full(n, 0.02)
    ct = CheckTimes(jnp.arange(n), jnp.ones(n), jnp.cumsum(dt), dt)
    cg = CostGeometry(0.05, GateGeometry(inner=0.2, outer=0.3, half_depth=0.02), 0.1)
    kwargs = dict(
        u_prev=jnp.zeros(4),
        gates=jnp.zeros((1, 6)).at[0, 3].set(1.0).at[0, 0].set(10.0),
        target_gates=jnp.zeros((1, 7)),
        obstacles_pos=jnp.full((1, 3), 10.0),
        obstacles_inflation=jnp.zeros(1),
        sigma=jnp.ones(4),
        cc=cc,
        cg=cg,
        ct=ct,
        dt_control=0.02,
    )
    U, dist_sq = jnp.zeros((n, 4)), jnp.full(n, 0.15**2)
    without = tracked_cost(pos, U, path_s, dist_sq, **kwargs)
    with_tunnel = tracked_cost(pos, U, path_s, dist_sq, corridor=tunnel, **kwargs)
    w = jnp.exp(-ct.t / cc.discount_tau)
    expected = cc.tunnel_weight * corridor_cost(pos[1:], path_s, tunnel, cc, w)
    assert float(expected) > 1.0  # the last check is outside the tunnel at the gate
    assert float(with_tunnel - without) == pytest.approx(float(expected), rel=1e-4)


@pytest.mark.unit
def test_gate_distances_of_the_path_window():
    tracker = PathTracker(planner=None)
    tracker._reference = SimpleNamespace(s_gates=np.array([2.0, 5.0]))
    tracker._progress = 1.0
    tracker._offsets = np.array([-2.0, 0.0, 1.0, 2.5, 3.0])
    # window points at progress 0 (clipped), 1, 2, 3.5, 4
    np.testing.assert_allclose(tracker.gate_distances(), [2.0, 1.0, 0.0, 1.5, 1.0])


@pytest.mark.unit
def test_corridor_is_off_by_default():
    assert load_mppi_config().costs.tunnel_weight == 0.0
