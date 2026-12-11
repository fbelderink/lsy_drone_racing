"""Temperature cooling between MPPI iterations within one control step.

After Wang et al., "Information-Theoretic Adaptive Cooling for Deterministic MPPI via Entropy
Feedback" (ITAC). Each control step runs `n_iterations` MPPI iterations, each sampling around the
nominal sequences of the previous one. The first iteration's temperature lambda comes from
`mppi/update.adaptive_lambda`; afterwards the schedule decides:

- "adaptive": lambda is found again by `adaptive_lambda` at every iteration, the noise is fixed.
- "fixed_lambda": the first iteration's lambda is kept, the noise is fixed.
- "geometric": lambda and the noise covariance shrink by Gamma = nu^2 per iteration.
- "itac": lambda and the noise covariance shrink by the entropy feedback Gamma(H) of the paper,
  Gamma_base(H) = nu^2 (1 - H) wrapped in its anti-glassification barrier.

Shrinking the covariance with lambda keeps lambda * Sigma^-1 fixed, as in the paper. The noise
standard deviations therefore shrink by sqrt(Gamma).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np

if TYPE_CHECKING:
    from jax import Array

COOLING_MODES = ("adaptive", "fixed_lambda", "geometric", "itac")
# Lower bound of Gamma. Gamma_base(1) = 0 for uniform weights would set lambda to zero, and the
# softmin weights to NaN.
GAMMA_MIN = 1e-3


@dataclass(frozen=True)
class CoolingSchedule:
    """How many MPPI iterations run per control step and how the temperature changes between them.

    Frozen, so it can be a compile-time constant of the jitted update.

    Attributes:
        n_iterations: MPPI iterations per control step; 1 is plain MPPI.
        mode: One of COOLING_MODES, see the module docstring.
        nu: Base decay rate; lambda shrinks by nu^2 per iteration ("geometric") or by at most nu^2
            ("itac").
        rho: Risk rho_2 of the Monte Carlo error bound, sets the critical entropy H_c.
        eps: Precision epsilon_2 of the Monte Carlo error bound, sets the critical entropy H_c.
        kappa: Steepness of the barrier's sigmoid around the critical entropy.
        protect: Decay Gamma_protect below the critical entropy, as a fraction of nu^2.
    """

    n_iterations: int = 1
    mode: str = "adaptive"
    nu: float = 1.0
    rho: float = 0.1
    eps: float = 0.5
    kappa: float = 20.0
    protect: float = 0.9

    def __post_init__(self):
        """Check the mode and the iteration count.

        Raises:
            ValueError: If the mode is unknown or n_iterations < 1.
        """
        if self.mode not in COOLING_MODES:
            raise ValueError(f"Unknown cooling mode {self.mode}, expected one of {COOLING_MODES}")
        if self.n_iterations < 1:
            raise ValueError(f"n_iterations must be at least 1, got {self.n_iterations}")

    @property
    def cools(self) -> bool:
        """Whether lambda and the noise shrink between iterations."""
        return self.mode in ("geometric", "itac")


def normalized_entropy(weights: Array) -> Array:
    """Shannon entropy of normalized importance weights divided by its maximum log(M).

    Args:
        weights: Normalized weights with shape (M,), summing to 1.

    Returns:
        The entropy in [0, 1]: 1 for uniform weights, 0 when one sample has all the weight.
    """
    entropy = -jnp.sum(jax.scipy.special.xlogy(weights, weights))
    return entropy / np.log(weights.shape[0])


def critical_entropy(rho: float, eps: float) -> float:
    """Entropy H_c below which the Monte Carlo error bound cannot hold (ITAC, Theorem 2).

    Args:
        rho: Risk of the error bound.
        eps: Additive precision of the error bound.

    Returns:
        H_c = log((1 + sqrt(2)) / (rho * eps^2)) in nats.
    """
    return float(np.log((1 + np.sqrt(2)) / (rho * eps**2)))


def cooling_factor(weights: Array, schedule: CoolingSchedule) -> Array:
    """Factor Gamma by which lambda and the noise covariance shrink after an iteration.

    Args:
        weights: Normalized importance weights of the iteration with shape (M,).
        schedule: The cooling schedule.

    Returns:
        Gamma in [GAMMA_MIN, 1]; 1 for the modes that do not cool.
    """
    nu_sq = schedule.nu**2
    if schedule.mode == "geometric":
        return jnp.float32(nu_sq)
    if schedule.mode != "itac":
        return jnp.float32(1.0)
    h = normalized_entropy(weights)
    h_critical = critical_entropy(schedule.rho, schedule.eps) / np.log(weights.shape[0])
    gamma_base = nu_sq * (1 - h)
    gamma_protect = schedule.protect * nu_sq
    barrier = jax.nn.sigmoid(schedule.kappa * (h - h_critical))
    return jnp.maximum(gamma_protect + (gamma_base - gamma_protect) * barrier, GAMMA_MIN)
