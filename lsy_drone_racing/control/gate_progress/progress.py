"""Accumulated gate progress G of a trajectory.

Every state k of a trajectory gets G_k = n_k + h(d_k / L_k): n_k is the number of the next gates the
trajectory has passed through their openings up to state k, and h (`gate_progress/shape.py`) grows
to 1 as the state approaches the gate that is next for it. d_k is the distance to that gate's
center and L_k the distance from the center of the gate before it to its center. A state that has
crossed a gate holds the full +1 for it and is measured towards the following gate.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax.numpy as jnp
import numpy as np

from lsy_drone_racing.control.mpcc.mppi_mpcc import gate_crossing_events

if TYPE_CHECKING:
    from collections.abc import Callable

    from jax import Array
    from numpy.typing import NDArray


def accumulated_gate_progress(
    pos: Array,
    next_gates: Array,
    active: Array,
    segment_starts: Array,
    shape_fn: Callable[[Array, float], Array],
    shape_param: float,
) -> Array:
    """Accumulated gate progress G of every state of a trajectory.

    Passes are counted as in `mppi_mpcc.gate_crossing_events`. After the last of next_gates is
    passed, or past the end of the sequence, h is 0 and G stays at the number of passes.

    Args:
        pos: Positions with shape (H + 1, 3).
        next_gates: Center and unit pass direction of the next gates in their order, with shape
            (n, 6).
        active: Whether each of the next gates exists, with shape (n,).
        segment_starts: Center of the gate before each of the next gates (the drone's start
            position before the first gate) with shape (n, 3), see `segment_starts`.
        shape_fn: Shape function h of the normalized distance, see `gate_progress/shape.py`.
        shape_param: Parameter of shape_fn.

    Returns:
        The accumulated gate progress with shape (H + 1,).
    """
    n_gates = next_gates.shape[0]
    _, pass_index = gate_crossing_events(pos, next_gates, active)
    # A pass between steps i and i + 1 counts from state i + 1 on
    state = jnp.arange(pos.shape[0])
    n_passed = jnp.sum(state[:, None] > pass_index[None, :], axis=1)

    target = jnp.minimum(n_passed, n_gates - 1)
    has_target = (n_passed < n_gates) & active[target]
    centers = next_gates[target, :3]
    distance = jnp.linalg.norm(centers - pos, axis=-1)
    length = jnp.linalg.norm(centers - segment_starts[target], axis=-1)
    h = jnp.where(has_target, shape_fn(distance / length, shape_param), 0.0)
    return n_passed + h


def segment_starts(
    obs: dict[str, NDArray[np.floating]],
    start_pos: NDArray[np.floating],
    next_gate_centers: NDArray[np.floating],
) -> NDArray[np.floating]:
    """Start of the segment that leads to each of the next gates.

    Args:
        obs: The current observation of the environment.
        start_pos: Position of the drone at the start of the episode with shape (3,).
        next_gate_centers: Centers of the next gates in their order with shape (n, 3), see
            `mppi_mpcc.next_gates`.

    Returns:
        The center of the gate passed last (start_pos before the first gate), followed by the
        centers of all next gates but the last, with shape (n, 3).
    """
    n_passed = int(obs["n_gates_passed"])
    if n_passed == 0:
        previous = np.asarray(start_pos)
    else:
        previous = obs["gates_pos"][int(obs["gate_sequence"][n_passed - 1])]
    return np.vstack((previous, np.asarray(next_gate_centers)[:-1]))
