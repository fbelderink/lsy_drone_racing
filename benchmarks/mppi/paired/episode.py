"""Fly one or more headless episodes of `AttitudeMPPI` and save one record per episode.

Called by `run.py`, one process per batch of seeds. Usage:

    PARAMS='{"grid": {...}}' python episode.py <source tree> <config> <seed,seed,...> <out.json>

The controller is imported from `<source tree>`, which must be first on PYTHONPATH, so another
checkout (e.g. a `git worktree` of origin/dev) can be flown with the same script.
"""

import json
import os
import sys
import time
import warnings
from pathlib import Path

import gymnasium
import jax
import numpy as np
from gymnasium.wrappers.jax_to_numpy import JaxToNumpy

import lsy_drone_racing
from lsy_drone_racing.control.attitude_mppi import AttitudeMPPI
from lsy_drone_racing.utils import load_config

warnings.filterwarnings("ignore")


def main(tree: str, config: str, seeds: str, out: str):
    """Fly the seeds and write their records to `out` after every episode."""
    root = Path(lsy_drone_racing.__file__).parents[1]
    assert root.resolve() == Path(tree).resolve(), f"imported {root}, expected {tree}"
    records = []
    for seed in map(int, seeds.split(",")):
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
        ctrl = AttitudeMPPI(obs, info, cfg)
        steps, passed_at, n_passed, horizon, step_ms = 0, [], 0, [], []
        # Time the jitted MPPI step alone too, the same way in every tree
        mppi_ms, jitted_step = [], ctrl._step

        def timed_step(*args: object, **kwargs: object) -> object:
            t = time.perf_counter()
            out = jax.block_until_ready(jitted_step(*args, **kwargs))
            mppi_ms.append(1e3 * (time.perf_counter() - t))
            return out

        ctrl._step = timed_step
        while True:
            t0 = time.perf_counter()
            action = ctrl.compute_control(obs, info)
            step_ms.append(1e3 * (time.perf_counter() - t0))
            # Horizon length of this step; trees without the time grid plan a fixed 0.6 s
            lengths = getattr(ctrl, "_lengths", None)
            horizon.append(float(lengths[ctrl._grid_index]) if lengths is not None else 0.6)
            obs, reward, terminated, truncated, info = env.step(action)
            steps += 1
            if int(obs["n_gates_passed"]) > n_passed:
                n_passed = int(obs["n_gates_passed"])
                passed_at.append(steps)
            if (
                terminated
                or truncated
                or ctrl.step_callback(action, obs, reward, terminated, truncated, info)
            ):
                break
        # Steps at which the gate after next was really passed within the planned horizon
        covered = []
        for k in range(steps):
            done = sum(p <= k for p in passed_at)
            if done + 1 < len(passed_at):
                covered.append((passed_at[done + 1] - k) / cfg.env.freq <= horizon[k])
        records.append(
            {
                "seed": seed,
                "gates": n_passed,
                "n_gates": len(obs["gate_sequence"]),
                "time": steps / cfg.env.freq,
                "ms_median": float(np.median(step_ms)),
                "ms_p95": float(np.percentile(step_ms, 95)),
                "mppi_ms_median": float(np.median(mppi_ms)),
                "mppi_ms_p95": float(np.percentile(mppi_ms, 95)),
                "two_gate_coverage": float(np.mean(covered)) if covered else None,
                "truncated": bool(truncated),
            }
        )
        env.close()
        Path(out).write_text(json.dumps(records))


if __name__ == "__main__":
    main(*sys.argv[1:5])
