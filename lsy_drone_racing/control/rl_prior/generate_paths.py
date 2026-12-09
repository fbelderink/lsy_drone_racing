"""Generate the pool of training paths: our planner's paths on randomized instances of a race track.

Every path belongs to one track instance of a scenario (`config/scenarios/training/`: the race
track with a randomization, see `load_scenario`), randomized exactly like the race env does it at
reset (`RaceCoreEnv`'s track randomization with the scenario's `[env.randomizations]`). The planner
(`SplinePlanner`) plans once through the true poses of all gates and avoids all obstacles, as
after every gate and obstacle has been revealed. Paths that still touch an obstacle pole (the
planner gives up on some collisions) are rejected and replaced by the path of another instance.
Paths through the nominal poses of unrevealed gates are ordinary samples of the same distribution,
as the nominal track is its center.

The paths are sampled every `ds` meters of arc length, like MPPI's path window, and continued
straight along their final tangent for `tail` meters, so that windows ahead of the progress stay
valid up to the end. All paths are padded the same way to a common number of points.

The pool is written to `logs/rl_prior/paths/<scenario>_s<seed>_n<n_paths>.npz` with:

- `points` (N, P, 3): the sampled paths, float32
- `length` (N,): the length of every path in meters, without the tail
- `gate_s` (N, G): the progress in meters of every gate passage along its path
- `gates_pos`, `gates_normal` (N, G, 3): the gate poses in passage order, the normal pointing in
  the direction of flight
- `obstacles_pos` (N, O, 3): the obstacle positions
- `start_pos` (N, 3): the drone's start position the path begins at
- `meta`: JSON with the scenario, seeds, `ds`, `tail`, the number of rejected paths and the git
  commit

The race env's seeds of a pool depend on its scenario and `seed`. Pools of different scenarios
therefore have independent track instances (not the same draws scaled), and a pool generated with
another `seed` is a held-out set. Pools of several scenarios are combined when loading them, see
`paths.load_pool`. Run as:

    $ python lsy_drone_racing/control/rl_prior/generate_paths.py --scenario=training/rand_2x
    $ python lsy_drone_racing/control/rl_prior/generate_paths.py --scenario=training/rand_2x \
        --n_paths=1000 --seed=1  # held out
"""

from __future__ import annotations

import json
import logging
import subprocess
import time
import zlib
from pathlib import Path

import fire
import jax.numpy as jnp
import numpy as np

from lsy_drone_racing.control.planner.high_level_planner import SplinePlanner
from lsy_drone_racing.control.utils.utils import (
    drone_collision_radius,
    gate_poses_in_sequence,
    obstacle_radius,
)
from lsy_drone_racing.envs.race_core import RaceCoreEnv, obs
from lsy_drone_racing.utils import load_scenario

logger = logging.getLogger(__name__)

ROOT = Path(__file__).parents[3]
OUT_DIR = ROOT / "logs" / "rl_prior" / "paths"
SCENARIOS = ROOT / "config" / "scenarios"
SEEDS_PER_POOL = 1_000_000  # race env seeds of pool `seed` lie in [seed, seed + 1) * SEEDS_PER_POOL
SEEDS_PER_SCENARIO = 1_000  # batches per pool; scenarios start at different multiples of it
POLE_LENGTH = 1.6  # obstacle capsule below its position, see `envs/assets/obstacle.xml`


def main(
    scenario: str = "training/nominal",
    n_paths: int = 10_000,
    seed: int = 0,
    batch: int = 256,
    ds: float = 0.05,
    tail: float = 3.0,
    out: str | None = None,
):
    """Generate a pool of paths and write it as `.npz`.

    Args:
        scenario: Scenario whose track and randomizations are used: a name in `config/scenarios/`
            (e.g. `training/rand_2x`) or the path to a scenario file.
        n_paths: Number of paths, one per track instance.
        seed: Seed of the pool. Pools with different seeds have disjoint track instances.
        batch: Number of track instances randomized at once by the race env.
        ds: Spacing of the path points in meters, like the planner's `progress_ds`.
        tail: Straight continuation in meters after the end of every path.
        out: Output file, by default in `logs/rl_prior/paths/`.
    """
    file = scenario_file(scenario)
    name = f"{file.parent.name}/{file.stem}"
    cfg = load_scenario(file)
    cfg.sim.render = False
    # Independent instances per scenario: the same seeds would scale the same uniform draws
    first_seed = seed * SEEDS_PER_POOL + zlib.crc32(name.encode()) % 1000 * SEEDS_PER_SCENARIO
    env = RaceCoreEnv(
        n_envs=batch,
        n_drones=1,
        freq=cfg.env.freq,
        sim_config=cfg.sim,
        sensor_range=cfg.env.sensor_range,
        track=cfg.env.track,
        control_mode=cfg.env.control_mode,
        disturbances=cfg.env.get("disturbances"),
        randomizations=cfg.env.get("randomizations"),
        seed=seed,
        device="cpu",
    )

    contact = drone_collision_radius(cfg.sim.drone) + obstacle_radius()
    paths, rejected, b = [], 0, -1
    t0 = time.perf_counter()
    while len(paths) < n_paths:
        b += 1
        if b == SEEDS_PER_SCENARIO:
            raise ValueError(f"More than {SEEDS_PER_SCENARIO} batches, use a larger batch")
        data, _ = env._reset(env.data, seed=first_seed + b)
        # As after every gate and obstacle was revealed: the observation holds the true poses
        data = data.replace(
            gates_visited=jnp.ones_like(data.gates_visited),
            obstacles_visited=jnp.ones_like(data.obstacles_visited),
        )
        observations = {k: np.asarray(v) for k, v in obs(data).items()}
        for w in range(batch):
            if len(paths) == n_paths:
                break
            path = plan_path({k: v[w, 0] for k, v in observations.items()}, cfg, ds, tail)
            if obstacle_distance(path, ds) < contact:
                rejected += 1
                continue
            paths.append(path)
        rate = len(paths) / (time.perf_counter() - t0)
        print(f"{len(paths)}/{n_paths} paths, {rejected} rejected, {rate:.1f}/s", flush=True)

    pool = stack(paths)
    meta = {
        "scenario": name,
        "seed": seed,
        "batch_seeds": [first_seed, first_seed + b],
        "batch": batch,
        "ds": ds,
        "tail": tail,
        "rejected": rejected,
        "randomizations": cfg.env.get("randomizations", {}).to_dict()
        if cfg.env.get("randomizations")
        else {},
        "git_commit": _git_commit(),
    }
    out_file = Path(out) if out else OUT_DIR / f"{name.replace('/', '_')}_s{seed}_n{n_paths}.npz"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_file, **pool, meta=json.dumps(meta))
    n, p = pool["points"].shape[:2]
    print(f"Wrote {n} paths of {p} points ({pool['length'].mean():.1f} m on average) to {out_file}")


def scenario_file(scenario: str) -> Path:
    """The file of a scenario given by name in `config/scenarios/` or as path."""
    path = Path(scenario)
    if path.suffix == ".toml" and path.is_file():
        return path.resolve()
    path = SCENARIOS / f"{scenario}.toml"
    if not path.is_file():
        known = sorted(f"{p.parent.name}/{p.stem}" for p in SCENARIOS.glob("*/*.toml"))
        raise FileNotFoundError(f"No scenario {scenario!r}: neither a file nor one of {known}")
    return path


def plan_path(observation: dict[str, np.ndarray], cfg: dict, ds: float, tail: float) -> dict:
    """Plan the path of one track instance with every gate and obstacle revealed."""
    # The planner builds its first path through the observed gates without avoiding obstacles, and
    # only updates it (final waypoint, obstacle avoidance) once it sees gates being revealed
    hidden = {
        **observation,
        "gates_visited": np.zeros_like(observation["gates_visited"]),
        "obstacles_visited": np.zeros_like(observation["obstacles_visited"]),
    }
    planner = SplinePlanner(hidden, cfg)
    planner.plan(hidden)
    ref, _ = planner.plan(observation)

    s = np.arange(0.0, ref.length + tail + ds, ds)
    gates_pos, gates_normal = gate_poses_in_sequence(observation)
    return {
        "points": ref(s).astype(np.float32),  # straight continuation beyond the end
        "length": np.float32(ref.length),
        "gate_s": ref.gate_s.astype(np.float32),
        "gates_pos": gates_pos.astype(np.float32),
        "gates_normal": gates_normal.astype(np.float32),
        "obstacles_pos": observation["obstacles_pos"].astype(np.float32),
        "start_pos": observation["pos"].astype(np.float32),
    }


def obstacle_distance(path: dict, ds: float) -> float:
    """Smallest distance of the path (without its tail) to the axis of an obstacle pole."""
    points = path["points"][np.arange(len(path["points"])) * ds <= path["length"]]  # (P, 3)
    top = path["obstacles_pos"]  # (O, 3), every pole hangs POLE_LENGTH below its position
    z = np.clip(points[:, None, 2], top[:, 2] - POLE_LENGTH, top[:, 2])  # (P, O)
    dxy = np.linalg.norm(points[:, None, :2] - top[None, :, :2], axis=-1)
    return float(np.hypot(dxy, points[:, None, 2] - z).min())


def stack(paths: list[dict]) -> dict[str, np.ndarray]:
    """Stack the paths, padding them straight along their final direction to a common length."""
    n_points = max(len(p["points"]) for p in paths)
    padded = []
    for p in paths:
        points = p["points"]
        direction = (points[-1] - points[-2]) / np.linalg.norm(points[-1] - points[-2])
        step = np.linalg.norm(points[-1] - points[-2])
        k = np.arange(1, n_points - len(points) + 1, dtype=np.float32)[:, None]
        padded.append(np.concatenate((points, points[-1] + k * step * direction)))
    pool = {k: np.stack([p[k] for p in paths]) for k in paths[0] if k != "points"}
    return {"points": np.stack(padded), **pool}


def _git_commit() -> str:
    out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    return out.stdout.strip()


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    fire.Fire(main, serialize=lambda _: None)
