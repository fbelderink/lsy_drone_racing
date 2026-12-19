"""Tests of the planner's collision checks with the gates' frames (`planner/strategies.py`)."""

import numpy as np

from lsy_drone_racing.control.planner.strategies import gate_collisions
from lsy_drone_racing.control.utils.utils import gate_geometry


def test_clearance_per_gate():
    gate = gate_geometry()
    # two gates facing along x, a path crossing both 0.1 m off their centers
    gates_pos = np.array([[0.0, 0.0, 1.0], [2.0, 0.0, 1.0]])
    gates_quat = np.array([[0.0, 0.0, 0.0, 1.0]] * 2)
    x = np.linspace(-0.5, 2.5, 301)
    path = np.column_stack([x, np.full_like(x, 0.1), np.ones_like(x)])

    tight, wide = gate.inner - 0.1 - 0.02, gate.inner - 0.1 + 0.02
    depth = gate_collisions(path, gates_pos, gates_quat, gate, np.array([tight, wide])).depth
    hits = depth > -np.inf
    assert not hits[:, 0].any()
    assert hits[:, 1].any()
