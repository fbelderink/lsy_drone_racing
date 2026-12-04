"""Samplers of action sequences for the MPPI update, see `SampleFunction`.

Every sampler draws sequences around the nominal one, clips them to the input limits and keeps the
anchor samples (`with_anchor_samples`): the unperturbed nominal sequence and hovering, so the update
can keep the current plan or stop if every perturbation is worse.
"""

import jax
import jax.numpy as jnp
from jax import Array


def gaussian_samples(
    key: Array,
    U_nom: Array,
    *,
    sigma: Array,
    n_samples: int,
    lo: Array,
    hi: Array,
    U_hover: Array,
    n_near: int,
    near_fraction: float,
) -> Array:
    """Independent Gaussian noise per step and channel around the nominal sequence.

    sigma is the standard deviation per step and channel with shape (H, 4).
    """
    noise = jax.random.normal(key, (n_samples, *U_nom.shape), dtype=jnp.float32)
    # these samples keep the nominal far part, so the near actions are compared without far noise
    n_only_near = int(near_fraction * n_samples)
    noise = noise.at[:n_only_near, n_near:].set(0.0)
    samples = jnp.clip(U_nom + sigma * noise, lo, hi)

    return with_anchor(samples, U_nom, U_hover)


def with_anchor(samples: Array, U_nom: Array, U_hover: Array) -> Array:
    """Replace the first samples with the nominal and the hover sequence."""
    return samples.at[0].set(U_nom).at[1].set(U_hover)
