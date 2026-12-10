"""Fly one or more headless episodes of `AttitudeMPPI` and save one record per episode.

Called by `run.py`, one process per batch of seeds. Usage:

    PARAMS='{"grid": {...}}' python episode.py <source tree> <config> <seed,seed,...> <out.json>

With REALTIME=1 in the environment the control steps are paced, see below.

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

sys.path.insert(0, str(Path(__file__).parents[3] / "scripts"))
from bench_mppi import classify  # noqa: E402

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
        steps, passed_at, n_passed, horizon, step_ms, ess = 0, [], 0, [], [], []
        # Time the jitted MPPI step alone too, the same way in every tree
        mppi_ms, jitted_step, devices = [], ctrl._step, set()

        def timed_step(*args: object, **kwargs: object) -> object:
            t = time.perf_counter()
            out = jax.block_until_ready(jitted_step(*args, **kwargs))
            mppi_ms.append(1e3 * (time.perf_counter() - t))
            devices.update(str(d) for d in out[0].devices())
            return out

        ctrl._step = timed_step
        data = env.unwrapped.data
        gates_pos = np.asarray(data.gates_pos[0])
        obstacles_pos = np.asarray(data.obstacles_pos[0])
        last_pos, last_vel = obs["pos"], obs["vel"]
        # REALTIME=1 starts one step per control period, as on the drone, so that the device
        # idles between steps as it would there
        realtime = os.environ.get("REALTIME") == "1"
        while True:
            t0 = time.perf_counter()
            action = ctrl.compute_control(obs, info)
            step_ms.append(1e3 * (time.perf_counter() - t0))
            ess.append(ctrl._ess)  # effective sample size reached by this step's update
            if realtime:
                time.sleep(max(0.0, 1.0 / cfg.env.freq - (time.perf_counter() - t0)))
            # Horizon length of this step; trees without the time grid plan a fixed 0.6 s
            lengths = getattr(ctrl, "_lengths", None)
            horizon.append(float(lengths[ctrl._grid_index]) if lengths is not None else 0.6)
            # where the drone would be at the next observation, for the cause of a crash
            last_pos, last_vel = obs["pos"] + obs["vel"] / cfg.env.freq, obs["vel"]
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
                "ms_max": float(np.max(step_ms)),
                # Share of the steps that took longer than the control period
                "over_budget": float(np.mean(np.array(step_ms) > 1e3 / cfg.env.freq)),
                # The first of these steps as (index, ms, ms of it in the jitted MPPI step)
                "over_budget_steps": [
                    (k, round(t, 1), round(mppi_ms[k], 1))
                    for k, t in enumerate(step_ms)
                    if t > 1e3 / cfg.env.freq
                ][:20],
                "n_samples": ctrl._cfg.n_samples,
                "target_ess": ctrl._cfg.target_ess,
                # Effective sample size of the updates (count, not fraction); NaN steps had none
                "ess_median": float(np.nanmedian(ess)),
                "ess_p05": float(np.nanpercentile(ess, 5)),
                "ess_p95": float(np.nanpercentile(ess, 95)),
                "devices": sorted(devices),  # where the MPPI step's result lives
                # Peak of JAX's allocations on its default device since the process started,
                # None on the CPU, which keeps no such statistics
                "peak_mem_mb": (jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use", 0)
                / 2**20
                or None,
                "two_gate_coverage": float(np.mean(covered)) if covered else None,
                "truncated": bool(truncated),
                # How the episode ended when it did not finish: likely cause (see
                # `scripts/bench_mppi.py`), nearest gate and obstacle, position and speed
                "end": {
                    "cause": classify(np.asarray(last_pos), gates_pos, obstacles_pos)
                    if terminated and n_passed < len(obs["gate_sequence"])
                    else (
                        "timeout"
                        if truncated
                        else ("missed_gate" if n_passed < len(obs["gate_sequence"]) else None)
                    ),
                    "gate": int(np.argmin(np.linalg.norm(gates_pos - last_pos, axis=-1))),
                    "d_gate": float(np.min(np.linalg.norm(gates_pos - last_pos, axis=-1))),
                    "obstacle": int(
                        np.argmin(np.linalg.norm(obstacles_pos[:, :2] - last_pos[:2], axis=-1))
                    ),
                    "d_obstacle": float(
                        np.min(np.linalg.norm(obstacles_pos[:, :2] - last_pos[:2], axis=-1))
                    ),
                    "pos": [round(float(v), 3) for v in last_pos],
                    "speed": float(np.linalg.norm(last_vel)),
                },
            }
        )
        env.close()
        Path(out).write_text(json.dumps(records))


if __name__ == "__main__":
    main(*sys.argv[1:5])
