"""Samplers of action sequences for the MPPI update, see `SampleFunction`.

Every sampler draws sequences around the nominal one, clips them to the input limits and keeps the
anchor samples (`with_anchor_samples`): the unperturbed nominal sequence and hovering, so the update
can keep the current plan or stop if every perturbation is worse.
"""

import jax
import jax.numpy as jnp
from jax import Array


def gaussian_samples(
    key: Array, U_nom: Array, *, sigma: Array, n_samples: int, lo: Array, hi: Array, U_hover: Array
) -> Array:
    """Independent Gaussian noise per step and channel around the nominal sequence."""
    noise = jax.random.normal(key, (n_samples, *U_nom.shape), dtype=jnp.float32)
    samples = jnp.clip(U_nom + sigma * noise, lo, hi)

    return with_anchor(samples, U_nom, U_hover)


def correlated_samples(
    key: Array,
    U_nom: Array,
    *,
    sigma: Array,
    tau: float,
    dt: float,
    n_samples: int,
    lo: Array,
    hi: Array,
    U_hover: Array,
    white_fraction: float = 0.0,
) -> Array:
    """Gaussian noise correlated over the time `tau` around the nominal sequence.

    The noise is a stationary Ornstein-Uhlenbeck process: every action is perturbed with the
    standard deviation sigma, and neighbouring actions are correlated by a = exp(-dt / tau), so the
    samples explore smooth maneuvers instead of a new random command every step. The first
    `white_fraction` of the samples keep white noise.
    """
    a = jnp.exp(-dt / tau)
    t = jnp.arange(U_nom.shape[0])
    # noise_0 = white_0, noise_t = a * noise_(t-1) + sqrt(1 - a^2) * white_t
    gain = jnp.where(t == 0, 1.0, jnp.sqrt(1 - a**2))
    filt = jnp.where(t[:, None] >= t[None, :], a ** (t[:, None] - t[None, :]) * gain[None, :], 0.0)
    white = jax.random.normal(key, (n_samples, *U_nom.shape), dtype=jnp.float32)
    noise = jnp.einsum("ts,nsc->ntc", filt, white)
    is_white = jnp.arange(n_samples)[:, None, None] < white_fraction * n_samples
    noise = jnp.where(is_white, white, noise)
    samples = jnp.clip(U_nom + sigma * noise, lo, hi)

    return with_anchor(samples, U_nom, U_hover)


def with_anchor(samples: Array, U_nom: Array, U_hover: Array) -> Array:
    """Replace the first samples with the nominal and the hover sequence."""
    return samples.at[0].set(U_nom).at[1].set(U_hover)
