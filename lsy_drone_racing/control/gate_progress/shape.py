"""Shape functions h of the dense gate progress, see `gate_progress/progress.py`.

Each function takes the normalized distance r = d / L of a drone position to the next gate, where d
is its distance to the gate's center and L the distance from the previous gate's center (or the
start position) to the next gate's center. All are 1 at the gate (r = 0) and fall with r.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax.numpy as jnp

if TYPE_CHECKING:
    from jax import Array


def linear_shape(r: Array) -> Array:
    """Linear shape h = 1 - r, which is 0 at the previous gate and negative beyond it.

    Args:
        r: Normalized distances to the next gate with shape (...,).

    Returns:
        The shape values with shape (...,).
    """
    return 1.0 - r


def rational_shape(r: Array) -> Array:
    """Rational shape h = (1 - r^2) / (1 + r^2), which is 0 at the previous gate and tends to -1.

    It is the Cauchy shape 1 / (1 + r^2) rescaled to 0 at the previous gate. Beyond the previous
    gate (r > 1) it is negative, so it keeps pulling the drone towards the gate.

    Args:
        r: Normalized distances to the next gate with shape (...,).

    Returns:
        The shape values with shape (...,).
    """
    return (1.0 - r**2) / (1.0 + r**2)


def rescaled_gaussian_shape(r: Array) -> Array:
    """Gaussian shape exp(-r^2) rescaled to 0 at the previous gate; it tends to -0.58.

    h = (exp(-r^2) - exp(-1)) / (1 - exp(-1)), the Gaussian rescaled from [exp(-1), 1] to [0, 1]
    over the segment, like `rational_shape`. Beyond the previous gate (r > 1) it is negative.

    Args:
        r: Normalized distances to the next gate with shape (...,).

    Returns:
        The shape values with shape (...,).
    """
    at_previous_gate = jnp.exp(-1.0)
    return (jnp.exp(-(r**2)) - at_previous_gate) / (1.0 - at_previous_gate)


SHAPES = {
    "linear": linear_shape,
    "rational": rational_shape,
    "gauss_rescaled": rescaled_gaussian_shape,
}
