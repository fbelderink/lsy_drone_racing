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


def linear_shape(r: Array, param: float) -> Array:
    """Linear shape h = 1 - r, which is 0 at the previous gate and negative beyond it.

    Args:
        r: Normalized distances to the next gate with shape (...,).
        param: Unused, for the same signature as the other shapes.

    Returns:
        The shape values with shape (...,).
    """
    return 1.0 - r


def cauchy_shape(r: Array, a: float) -> Array:
    """Cauchy shape h = 1 / (1 + (a r)^2), which is 1 / (1 + a^2) at the previous gate.

    Args:
        r: Normalized distances to the next gate with shape (...,).
        a: Sharpness, > 1. Larger values concentrate the reward closer to the gate.

    Returns:
        The shape values with shape (...,).
    """
    return 1.0 / (1.0 + (a * r) ** 2)


def gaussian_shape(r: Array, b: float) -> Array:
    """Gaussian shape h = exp(-(b r)^2), which is exp(-b^2) at the previous gate.

    Args:
        r: Normalized distances to the next gate with shape (...,).
        b: Sharpness, > 1. Larger values concentrate the reward closer to the gate.

    Returns:
        The shape values with shape (...,).
    """
    return jnp.exp(-((b * r) ** 2))


def rational_shape(r: Array, param: float) -> Array:
    """Rational shape h = (1 - r^2) / (1 + r^2), which is 0 at the previous gate and tends to -1.

    It is the Cauchy shape with a = 1 rescaled to 0 at the previous gate: (2 h_cauchy - 1). Beyond
    the previous gate (r > 1) it is negative, so it keeps pulling the drone towards the gate.

    Args:
        r: Normalized distances to the next gate with shape (...,).
        param: Unused, for the same signature as the other shapes.

    Returns:
        The shape values with shape (...,).
    """
    return (1.0 - r**2) / (1.0 + r**2)


def clipped_rational_shape(r: Array, param: float) -> Array:
    """Rational shape clipped at 0, so it lies in [0, 1] and is flat beyond the previous gate.

    Args:
        r: Normalized distances to the next gate with shape (...,).
        param: Unused, for the same signature as the other shapes.

    Returns:
        The shape values with shape (...,).
    """
    return jnp.maximum(rational_shape(r, param), 0.0)


def rescaled_gaussian_shape(r: Array, param: float) -> Array:
    """Gaussian shape with b = 1 rescaled to 0 at the previous gate; it tends to -0.58.

    h = (exp(-r^2) - exp(-1)) / (1 - exp(-1)), the Gaussian rescaled from [exp(-1), 1] to [0, 1]
    over the segment, like `rational_shape`. Beyond the previous gate (r > 1) it is negative.

    Args:
        r: Normalized distances to the next gate with shape (...,).
        param: Unused, for the same signature as the other shapes.

    Returns:
        The shape values with shape (...,).
    """
    at_previous_gate = jnp.exp(-1.0)
    return (jnp.exp(-(r**2)) - at_previous_gate) / (1.0 - at_previous_gate)


SHAPES = {
    "linear": linear_shape,
    "cauchy": cauchy_shape,
    "gauss": gaussian_shape,
    "rational": rational_shape,
    "rational_clipped": clipped_rational_shape,
    "gauss_rescaled": rescaled_gaussian_shape,
}
