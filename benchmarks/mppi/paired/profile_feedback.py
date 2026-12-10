"""Where the time of the feedback MPPI step goes (JWS-31): ablations of the jitted step on the GPU.

    PARAMS='{...}' python benchmarks/mppi/paired/profile_feedback.py [--seed=101] [--steps=60]

Flies the first `steps` control steps of one episode with the controller to collect real inputs,
then times jitted pieces of the step on those inputs, one process, idle device:

- full: the controller's jitted step (`mppi_step_feedback`)
- sample: the sampler alone
- rollouts: sampler + the vmapped feedback rollouts (sum of the states, so nothing is dropped)
- rollouts_nopi: as rollouts, the tracking controller replaced by its value at the start
- rollouts_nopath: as rollouts, without the path tracking inside the scan
- rollouts_dyn: the scan with the dynamics only (offsets as actions)
- cost: rollouts + cost (no update)
"""

import json
import os
import time
import warnings
from collections.abc import Callable
from functools import partial
from pathlib import Path

import fire
import gymnasium
import jax
import jax.numpy as jnp
import numpy as np
from gymnasium.wrappers.jax_to_numpy import JaxToNumpy

import lsy_drone_racing
from lsy_drone_racing.control import attitude_mppi as am
from lsy_drone_racing.utils import load_config

warnings.filterwarnings("ignore")
UNROLL = int(os.environ.get("UNROLL", "1"))


def _time(fn: Callable, args_list: list, repeats: int = 3) -> tuple[float, float]:
    jax.block_until_ready(fn(*args_list[0]))
    ts = []
    for _ in range(repeats):
        for a in args_list:
            t = time.perf_counter()
            jax.block_until_ready(fn(*a))
            ts.append(1e3 * (time.perf_counter() - t))
    return float(np.median(ts)), float(np.percentile(ts, 95))


def main(
    seed: int = 101, steps: int = 60, config: str = "real_track.toml", only_full: bool = False
):
    """Collect the inputs of `steps` control steps and time the pieces on them."""
    root = Path(lsy_drone_racing.__file__).parents[1]
    cfg = load_config(root / "config" / config)
    cfg.sim.render = False
    cfg.controller.mppi = json.loads(os.environ.get("PARAMS", "{}"))
    env = JaxToNumpy(
        gymnasium.make(
            cfg.env.id,
            freq=cfg.env.freq,
            sim_config=cfg.sim,
            sensor_range=cfg.env.sensor_range,
            control_mode=cfg.env.control_mode,
            track=cfg.env.track,
            disturbances=cfg.env.get("disturbances"),
            randomizations=cfg.env.get("randomizations"),
            seed=seed,
        )
    )
    obs, info = env.reset()
    ctrl = am.AttitudeMPPI(obs, info, cfg)
    captured = []
    jitted = ctrl._step

    def capture(**kw: object) -> object:
        captured.append(kw)
        return jitted(**kw)

    ctrl._step = capture
    for _ in range(steps):
        action = ctrl.compute_control(obs, info)
        obs, _, term, trunc, info = env.step(action)
        if term or trunc:
            break
    env.close()
    print(f"collected {len(captured)} steps, sub-steps per rollout:", end=" ")

    # Rebuild the pieces from the jitted step's partial
    step_fn = jitted.__wrapped__ if hasattr(jitted, "__wrapped__") else None
    part = step_fn if isinstance(step_fn, partial) else None
    assert part is not None, "expected jax.jit(partial(mppi_step_feedback, ...))"
    kw = part.keywords
    print(sum(kw["n_sub"]))
    keys = list(captured[0])
    args_list = [tuple(c[k] for k in keys) for c in captured]

    def as_kwargs(f):  # noqa: ANN001, ANN202
        return jax.jit(lambda *a: f(**dict(zip(keys, a))))

    variants = {"full": as_kwargs(partial(am.mppi_step_feedback, **kw))}
    modes = ("sample", "rollouts", "rollouts_nopi", "rollouts_nopath", "rollouts_dyn", "cost")
    for mode in () if only_full else (*modes, "mean"):
        variants[mode] = as_kwargs(partial(_piece, mode=mode, **kw))
    for name, f in variants.items():
        p50, p95 = _time(f, args_list)
        print(f"{name:<16} p50 {p50:6.2f} ms  p95 {p95:6.2f} ms")


def _piece(  # noqa: ANN202, D417
    key,  # noqa: ANN001
    x0,  # noqa: ANN001
    U_nom,  # noqa: ANN001
    u_prev,  # noqa: ANN001
    gates,  # noqa: ANN001
    target_gates,  # noqa: ANN001
    path_window,  # noqa: ANN001
    obstacles_pos,  # noqa: ANN001
    obstacles_inflation,  # noqa: ANN001
    dist_acc,  # noqa: ANN001
    grid_index,  # noqa: ANN001
    grid_index_prev,  # noqa: ANN001, ARG001
    *,
    mode: str,
    **kw,  # noqa: ANN003
):
    """A part of `mppi_step_feedback`, see the module docstring."""
    sample_fn, params, grids = kw["sample_fn"], kw["params"], kw["grids"]
    sub_grids = kw["sub_grids"]
    n_sub, path_reach, dt, cfg, cg = kw["n_sub"], kw["path_reach"], kw["dt"], kw["cfg"], kw["cg"]
    sigma, lo, hi = kw["sigma"], kw["lo"], kw["hi"]
    from lsy_drone_racing.control.mppi.cost import (
        check_times,
        path_geometry,
        track_path_step,
        tracked_cost,
    )
    from lsy_drone_racing.control.mppi.dynamics import dynamics_step, select_grid
    from lsy_drone_racing.control.mppi.feedback import (
        SubSteps,
        TrackingPath,
        pursuit_reference,
        target_speeds,
        tracking_action,
    )

    grid = select_grid(grids, grid_index)
    sub_grid = select_grid(sub_grids, grid_index)
    sigma_steps = sigma * (dt / grid.dts[:, None]) ** cfg.sigma_dt_exponent
    D, m = sample_fn(key=key, U_nom=U_nom, sigma=sigma_steps)
    if mode == "sample":
        return jnp.sum(D) + jnp.sum(m)
    geom = path_geometry(path_window)
    path = TrackingPath(geom=geom, speed=target_speeds(geom, cfg.feedback))
    first = np.concatenate([[True] + [False] * (n - 1) for n in n_sub])
    sub = SubSteps(
        step=jnp.asarray(np.repeat(np.arange(len(n_sub)), n_sub)),
        first=jnp.asarray(first),
        dts=sub_grid.dts,
        disc=sub_grid.disc,
    )
    fc = cfg.feedback
    n_look = int(round(fc.lookahead / cfg.planner.progress_ds))
    pi0 = tracking_action(x0, *pursuit_reference(path, geom.start, n_look), fc, params, dist_acc)

    def one(Dk, mk):  # noqa: ANN001, ANN202
        def step_fn(carry, inputs):  # noqa: ANN001, ANN202
            x, i = carry
            k, dts, disc = inputs
            if mode == "rollouts_dyn":
                u = jnp.clip(Dk[k], lo, hi)
            elif mode == "rollouts_nopi":
                u = jnp.clip(mk * pi0 + Dk[k], lo, hi)
            else:
                pi = tracking_action(x, *pursuit_reference(path, i, n_look), fc, params, dist_acc)
                u = jnp.clip(mk * pi + Dk[k], lo, hi)
            x_next = dynamics_step(x, u, params, dts, disc, dist_acc)
            if mode in ("rollouts_nopath", "rollouts_dyn"):
                i_next, s, d2 = i + 1, x_next[0], x_next[1]
            else:
                i_next, s, d2 = track_path_step(
                    geom,
                    i,
                    x_next[:3],
                    cfg.planner.progress_max_speed * dts,
                    cfg.planner.progress_behind,
                    *path_reach,
                )
            return (x_next, i_next), (x_next, u, s, d2)

        _, (X, U, s, d2) = jax.lax.scan(
            step_fn, (x0, geom.start), (sub.step, sub.dts, sub.disc), unroll=UNROLL
        )
        return X, U, s, d2

    if mode == "mean":
        return jnp.sum(jnp.stack(one(D[0], m[0])[0]))
    X, U, s, d2 = jax.vmap(one)(D, m)
    if mode != "cost":
        return jnp.sum(X) + jnp.sum(U) + jnp.sum(s) + jnp.sum(d2)
    ct = check_times(grid.dts, n_sub)
    idx = jnp.nonzero(sub.first, size=D.shape[1])[0]

    def c(Xi, Ui, si, di):  # noqa: ANN001, ANN202
        pos = jnp.vstack((x0[None, :3], Xi[:, :3]))
        return tracked_cost(
            pos,
            Ui[idx],
            si,
            di,
            u_prev=u_prev,
            gates=gates,
            target_gates=target_gates,
            obstacles_pos=obstacles_pos,
            obstacles_inflation=obstacles_inflation,
            sigma=sigma,
            cc=cfg.costs,
            cg=cg,
            ct=ct,
            dt_control=dt,
        )

    return jnp.sum(jax.vmap(c)(X, U, s, d2))


if __name__ == "__main__":
    fire.Fire(main)
