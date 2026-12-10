"""Tests of the two-agent MPPI (`mppi/multi_agent.py`, `joint_feedback_rollouts`)."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from crazyflow.dynamics import Dynamics, load_params

from lsy_drone_racing.control.mppi.config import load_mppi_config
from lsy_drone_racing.control.mppi.cost import check_times, path_geometry
from lsy_drone_racing.control.mppi.dynamics import action_limits, build_grids, select_grid
from lsy_drone_racing.control.mppi.feedback import (
    FeedbackModel,
    SubSteps,
    TrackingPath,
    feedback_rollout,
    joint_feedback_rollouts,
    target_speeds,
)
from lsy_drone_racing.control.mppi.multi_agent import (
    OtherPlan,
    interaction_cost,
    plan_at,
    progress_on_path,
)
from lsy_drone_racing.control.mppi.update import adaptive_lambda, adaptive_lambdas


@pytest.fixture(scope="module")
def params() -> dict:
    return load_params(Dynamics.so_rpy_rotor_drag, "cf21B_500")


@pytest.fixture(scope="module")
def cfg():  # noqa: ANN201
    return load_mppi_config()


def _path(y: float, n: int = 300, ds: float = 0.05) -> TrackingPath:
    s = np.arange(n) * ds - 0.5
    window = np.column_stack([s, np.full(n, y), np.ones(n), s]).astype(np.float32)
    return path_geometry(jnp.asarray(window))


def _sub(params: dict, dts: np.ndarray, n_sub: tuple[int, ...]) -> SubSteps:
    sub_dts = np.repeat(dts / np.asarray(n_sub), n_sub)
    grid = select_grid(build_grids(params, sub_dts[None]), 0)
    first = np.concatenate([[True] + [False] * (n - 1) for n in n_sub])
    return SubSteps(
        step=jnp.asarray(np.repeat(np.arange(len(n_sub)), n_sub)),
        first=jnp.asarray(first),
        dts=grid.dts,
        disc=grid.disc,
    )


@pytest.mark.unit
def test_multi_agent_is_off_by_default(cfg):  # noqa: ANN001
    assert not cfg.multi_agent.enabled


@pytest.mark.unit
def test_joint_rollouts_match_separate_ones(params: dict, cfg):  # noqa: ANN001
    """Both drones' samples in one batch give the rollouts each drone would get alone."""
    lo, hi = action_limits(params)
    n_sub = (1,) * 4 + (2,) * 4
    subs = [
        _sub(params, np.array([0.02] * 4 + [0.1] * 4, dtype=np.float32), n_sub),
        _sub(params, np.array([0.02] * 4 + [0.16] * 4, dtype=np.float32), n_sub),
    ]
    models, x0s, samples = [], [], []
    key = jax.random.key(0)
    for k, (y, n, d) in enumerate([(0.0, 5, 0.0), (0.6, 3, 0.4)]):
        geom = _path(y)
        models.append(
            FeedbackModel(
                path=TrackingPath(geom, target_speeds(geom, cfg.feedback)),
                lo=lo,
                hi=hi,
                params=params,
                fc=cfg.feedback,
                dist_acc=jnp.array([0.0, 0.0, d]),
                max_speed=cfg.planner.progress_max_speed,
                progress_behind=cfg.planner.progress_behind,
                path_reach=(2, 8),
                n_lookahead=6,
            )
        )
        x0s.append(jnp.zeros(13).at[1].set(y + 0.05).at[2].set(1.0))
        D = 0.05 * jax.random.normal(jax.random.fold_in(key, k), (n, 8, 4))
        samples.append((D, jnp.ones(n).at[-1].set(0.0)))

    joint = joint_feedback_rollouts(x0s, samples, models, subs)
    for x0, sample, model, sub, r in zip(x0s, samples, models, subs, joint):
        alone = jax.vmap(
            lambda s, x0=x0, model=model, sub=sub: feedback_rollout(
                x0, s, sub=sub, **model._asdict()
            )
        )(sample)
        for a, b in zip(r, alone):
            np.testing.assert_allclose(a, b, atol=1e-5)


@pytest.mark.unit
def test_joint_bisection_matches_separate_ones():
    costs = [jnp.linspace(0.0, 50.0, 400) ** 1.5, jnp.linspace(0.0, 3.0, 64)]
    for c, lam in zip(costs, adaptive_lambdas(costs, 0.05)):
        assert float(lam) == pytest.approx(float(adaptive_lambda(c, 0.05)), rel=1e-6)


def _cost(cfg, pos: np.ndarray, other: np.ndarray, **mc: float) -> float:  # noqa: ANN001
    dts = jnp.full(4, 0.02)
    ct = check_times(dts, (1, 1, 1, 1))
    geom = _path(0.0)
    pos = jnp.asarray(pos, dtype=jnp.float32)
    other = jnp.asarray(other, dtype=jnp.float32)
    ma = dataclasses.replace(cfg.multi_agent, **mc)
    return float(
        interaction_cost(
            pos,
            progress_on_path(geom, pos[1:]),
            other,
            progress_on_path(geom, other),
            jnp.ones(()),
            ct,
            0.02,
            cfg.costs,
            ma,
        )
    )


@pytest.mark.unit
def test_collision_barrier_is_taller_below_the_other_drone(cfg):  # noqa: ANN001
    other = np.tile([1.0, 0.0, 1.0], (4, 1))
    below = np.tile([1.0, 0.0, 0.7], (5, 1))
    above = np.tile([1.0, 0.0, 1.3], (5, 1))
    weights = {"collision_weight": 1.0, "radius_up": 0.2, "radius_down": 0.4}
    assert _cost(cfg, above, other, **weights) == 0.0  # outside the ellipsoid above
    assert _cost(cfg, below, other, **weights) > 0.0  # inside below, in the downwash
    far = np.tile([2.0, 0.0, 1.0], (5, 1))
    assert _cost(cfg, far, other, **weights, contact_weight=100.0) == 0.0


@pytest.mark.unit
def test_contact_and_behind_weights(cfg):  # noqa: ANN001
    other = np.tile([1.0, 0.0, 1.0], (4, 1))
    touching = np.tile([1.05, 0.0, 1.0], (5, 1))
    assert _cost(cfg, touching, other, contact_weight=100.0) == pytest.approx(100.0, rel=0.05)
    behind = np.tile([0.85, 0.0, 1.0], (5, 1))
    once = _cost(cfg, behind, other, collision_weight=1.0)
    assert _cost(cfg, behind, other, collision_weight=1.0, behind_factor=3.0) == pytest.approx(
        3 * once
    )


@pytest.mark.unit
def test_plan_is_interpolated_and_held():
    plan = OtherPlan(
        t=jnp.array([0.0, 1.0]), pos=jnp.array([[0.0, 0.0, 1.0], [2.0, 0.0, 1.0]]), valid=1.0
    )
    np.testing.assert_allclose(plan_at(plan, jnp.array([0.5, 3.0]))[:, 0], [1.0, 2.0])
