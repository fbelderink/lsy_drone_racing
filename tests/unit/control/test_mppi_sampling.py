"""Tests of the sampling noise of the MPPI controller (`mppi/sampling.py`)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from lsy_drone_racing.control.mppi.sampling import correlated_samples

H, N, TAU, DT = 30, 20000, 0.1, 0.02


def _noise(white_fraction: float) -> np.ndarray:
    U_nom = jnp.zeros((H, 1))
    samples = correlated_samples(
        jax.random.key(0),
        U_nom,
        sigma=jnp.ones(1),
        tau=TAU,
        dt=DT,
        n_samples=N,
        lo=jnp.full(1, -10.0),
        hi=jnp.full(1, 10.0),
        U_hover=U_nom,
        white_fraction=white_fraction,
    )
    return np.asarray(samples)[2:, :, 0]  # without the nominal and the hover anchors


def test_correlated_noise_is_stationary():
    noise = _noise(0.0)
    assert noise.std(axis=0) == pytest.approx(np.ones(H), abs=0.03)
    lag1 = np.mean(noise[:, 1:] * noise[:, :-1], axis=0)
    assert lag1 == pytest.approx(np.full(H - 1, np.exp(-DT / TAU)), abs=0.03)


def test_white_fraction_keeps_white_samples():
    noise = _noise(0.5)
    white, correlated = noise[: N // 2 - 2], noise[N // 2 :]
    assert np.mean(white[:, 1:] * white[:, :-1]) == pytest.approx(0.0, abs=0.01)
    assert np.mean(correlated[:, 1:] * correlated[:, :-1]) == pytest.approx(
        np.exp(-DT / TAU), abs=0.01
    )
