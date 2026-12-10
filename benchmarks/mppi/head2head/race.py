"""Fly headless two-drone races and save one record per race.

Called by `run.py`, one process per batch of seeds. Usage:

    python race.py <config> <ego> <opponent> <seed,seed,...> <out.json> [max_time]

Every seed is flown twice, with the two racers in swapped start slots. The seed fixes the track,
the disturbances and the randomization of each start slot, so the two races differ only in who
starts where.

In `MultiDroneRaceEnv`, two drones that touch are both disabled; there is no physical response.
A drone that finishes or is disabled is moved out of the arena, so it cannot be hit anymore. A
drone whose controller reaches the end of its path without having passed all gates is retired the
same way (cause `missed_gate`).
"""

from __future__ import annotations

import copy
import json
import sys
import time
import warnings
from pathlib import Path
from typing import TYPE_CHECKING

import jax.numpy as jnp
import numpy as np
from crazyflow.sim.sim import sync_sim2mjx

import lsy_drone_racing
from lsy_drone_racing.control.planner.high_level_planner import SplinePlanner
from lsy_drone_racing.envs.multi_drone_race import MultiDroneRaceEnv
from lsy_drone_racing.utils import load_config

sys.path.insert(0, str(Path(__file__).parent))
from opponents import RACERS  # noqa: E402

if TYPE_CHECKING:
    from ml_collections import ConfigDict

warnings.filterwarnings("ignore")

ROOT = Path(lsy_drone_racing.__file__).parents[1]
START_SPACING = 0.4  # m between the two start positions, as in `multi_level2.toml`
# Lead in meters along the path that a drone needs to count as ahead, so that two drones side by
# side do not count as overtaking each other back and forth
OVERTAKE_MARGIN = 0.2
NAMES = ("ego", "opp")


def two_drone_track(track: ConfigDict) -> ConfigDict:
    """The track with two start positions.

    A config with one start (`real_track.toml`) gets two, `START_SPACING` apart around it, side by
    side across the direction to the first gate, so both are equally far from it. A config that
    already has two drones is used as it is.
    """
    track = copy.deepcopy(track)
    if len(track.drones) == 2:
        return track
    assert len(track.drones) == 1, f"expected 1 or 2 start positions, got {len(track.drones)}"
    start = dict(track.drones[0])
    first_gate = track.gates[abs(track.gate_order[0]) - 1]
    d = np.array(first_gate["pos"][:2]) - np.array(start["pos"][:2])
    d /= np.linalg.norm(d)
    left = np.array([-d[1], d[0], 0.0])
    track.drones = [
        start | {"pos": (np.array(start["pos"]) + side * START_SPACING / 2 * left).tolist()}
        for side in (1, -1)
    ]
    return track


class ContactProbe:
    """What a drone touched in the last step.

    The environment only reports that a drone is disabled, and moves it away in the same step. The
    probe simulates that step again from the data before it, which gives the same states, and
    reads the contacts there.
    """

    def __init__(self, env: MultiDroneRaceEnv):
        """Build the functions of one environment step."""
        self._env = env
        self._apply_action = env.build_apply_action_fn()
        self._sim_step = env.sim.build_step_fn()

    def __call__(self, data: object, action: np.ndarray) -> tuple[np.ndarray, list[set[str]]]:
        """Positions after the step and, per drone, the names of the bodies it touches."""
        sim = self._env.sim
        data = self._apply_action(jnp.asarray(action), data)
        sim_data = self._sim_step(data.sim_data, sim.freq // self._env.settings.freq)
        gate_ids, obstacle_ids = self._env.mocap_ids
        mjx_data = sim.mjx_data
        pos = mjx_data.mocap_pos.at[..., gate_ids, :].set(data.gates_pos)
        quat = mjx_data.mocap_quat.at[..., gate_ids, :].set(jnp.roll(data.gates_quat, 1, axis=-1))
        pos = pos.at[..., obstacle_ids, :].set(data.obstacles_pos)
        mjx_data = mjx_data.replace(mocap_pos=pos, mocap_quat=quat)
        _, mjx_data = sync_sim2mjx(sim_data, mjx_data, sim.mjx_model)
        contact = mjx_data._impl.contact
        touching = np.asarray(contact.dist[0]) < 0
        model = sim.mj_model
        bodies = [
            [model.body(model.geom_bodyid[g]).name for g in np.asarray(geoms[0])[touching]]
            for geoms in (contact.geom1, contact.geom2)
        ]
        touched = [set(), set()]
        for a, b in zip(*bodies):
            for i in range(2):
                for own, other in ((a, b), (b, a)):
                    if own == f"drone:{i}" and other != "world":
                        touched[i].add(other)
        return np.asarray(sim_data.states.pos[0]), touched


def crash_cause(touched: set[str], pos: np.ndarray, low: np.ndarray, high: np.ndarray) -> str:
    """Why a drone was disabled: what it touched, else which limit of the arena it left."""
    for kind in ("drone", "gate", "obstacle"):
        if any(body.startswith(kind) for body in touched):
            return kind
    if pos[2] < low[2]:
        return "ground"
    return "out_of_bounds" if np.any(pos < low) or np.any(pos > high) else "unknown"


def fly(
    config_name: str, ego: str, opponent: str, seed: int, ego_slot: int, max_time: float
) -> dict:
    """Fly one race with `ego` in start slot `ego_slot` and return its record."""
    config = load_config(ROOT / "config" / config_name)
    config.sim.render = False
    config.env.track = two_drone_track(config.env.track)
    freq = config.env.freq
    env = MultiDroneRaceEnv(
        freq=freq,
        sim_config=config.sim,
        track=config.env.track,
        sensor_range=config.env.sensor_range,
        control_mode=config.env.control_mode,
        disturbances=config.env.get("disturbances"),
        randomizations=config.env.get("randomizations"),
        seed=seed,
        max_episode_steps=int(max_time * freq),
    )
    obs, info = env.reset()
    obs = {k: np.asarray(v) for k, v in obs.items()}
    n_total = obs["gate_sequence"].shape[-1]
    # slot (drone index in the environment) of "ego" and "opp"
    slots = (ego_slot, 1 - ego_slot)
    racers = [None, None]
    for k, (name, slot) in enumerate(zip((ego, opponent), slots)):
        cfg = copy.deepcopy(config)
        # The opponent samples its own noise, also when both racers are MPPIs
        overrides = cfg.controller.get("mppi", {})
        cfg.controller.mppi = {**overrides, "rng_seed": k}
        racers[slot] = RACERS[name](obs, {**info, "rank": slot}, cfg)
    probe = ContactProbe(env)
    start_pos = obs["pos"].copy()
    low, high = np.asarray(env.data.pos_limit_low), np.asarray(env.data.pos_limit_high)

    # One path for both drones, from between the starts, to compare their progress
    middle = {k: v[0] for k, v in obs.items()}
    middle["pos"] = obs["pos"].mean(axis=0)
    path, _ = SplinePlanner(middle, config).plan(middle)
    s_gates = np.concatenate(([0.0], path.s_gates))
    progress = np.zeros(2)

    actions = np.zeros((2, 4), dtype=np.float32)
    alive = np.array([True, True])
    gates = np.zeros(2, dtype=int)
    passed_at = [[], []]  # per slot: step at which every gate was passed
    finish_step, cause, end_step = [None, None], [None, None], [None, None]
    step_ms = [[], []]
    min_distance = float(np.linalg.norm(obs["pos"][0] - obs["pos"][1]))
    leader, overtakes = 0, [0, 0]  # leader: +1 slot 0, -1 slot 1, 0 not decided yet
    collision_time = None

    for step in range(1, int(max_time * freq) + 1):
        for i in np.flatnonzero(alive):
            t0 = time.perf_counter()
            actions[i] = racers[i].compute_control(obs, {**info, "rank": int(i)})
            step_ms[i].append(1e3 * (time.perf_counter() - t0))
        before = env.data
        next_obs, _, _, _, info = env.step(jnp.asarray(actions))
        next_obs = {k: np.asarray(v) for k, v in next_obs.items()}
        disabled = np.asarray(env.data.disabled_drones[0])
        pos = next_obs["pos"]
        newly = alive & disabled
        touched = [set(), set()]
        if newly.any():
            pos, touched = probe(before, actions)
            # The replayed step must match the real one, which the survivors show
            survivors = ~disabled
            assert np.allclose(pos[survivors], next_obs["pos"][survivors], atol=1e-4)
        if alive.all():
            min_distance = min(min_distance, float(np.linalg.norm(pos[0] - pos[1])))
        for i in np.flatnonzero(alive):
            if next_obs["n_gates_passed"][i] > gates[i]:
                gates[i] = next_obs["n_gates_passed"][i]
                passed_at[i].append(step)
            if gates[i] == n_total:
                finish_step[i], end_step[i] = step, step
            elif newly[i]:
                cause[i], end_step[i] = crash_cause(touched[i], pos[i], low, high), step
                if cause[i] == "drone":
                    collision_time = step / freq
            elif racers[i].finished:
                cause[i], end_step[i] = "missed_gate", step
                env.data = env.data.replace(
                    disabled_drones=env.data.disabled_drones.at[0, i].set(True)
                )
        alive = np.array([end_step[i] is None for i in range(2)])
        obs = next_obs
        if alive.all():
            for i in range(2):
                # Progress along the shared path, kept between the last and the next gate
                s = path.project(obs["pos"][i], s_pred=progress[i])
                lo, hi = s_gates[gates[i]], s_gates[min(gates[i] + 1, n_total)]
                progress[i] = np.clip(s, lo, hi)
            lead = progress[0] - progress[1]
            if abs(lead) > OVERTAKE_MARGIN:
                now = 1 if lead > 0 else -1
                if leader == -now:
                    overtakes[0 if now == 1 else 1] += 1
                leader = now
        if not alive.any():
            break
    env.close()

    for i in range(2):
        if end_step[i] is None:
            cause[i], end_step[i] = "timeout", step
    finishers = [i for i in range(2) if finish_step[i] is not None]
    winner = None
    if finishers:
        best = min(finish_step[i] for i in finishers)
        first = [i for i in finishers if finish_step[i] == best]
        winner = NAMES[slots.index(first[0])] if len(first) == 1 else "tie"
    gate_first = []  # who passed the k-th gate of the race first
    for k in range(max(len(p) for p in passed_at)):
        at = [passed_at[s][k] if k < len(passed_at[s]) else np.inf for s in slots]
        gate_first.append("tie" if at[0] == at[1] else NAMES[int(at[1] < at[0])])
    drones = {
        name: {
            "controller": controller,
            "slot": slot,
            "start_pos": [round(float(v), 4) for v in start_pos[slot]],
            "finished": finish_step[slot] is not None,
            "time": None if finish_step[slot] is None else finish_step[slot] / freq,
            "end_time": end_step[slot] / freq,
            "gates": int(gates[slot]),
            "cause": cause[slot],
            "overtakes": overtakes[slot],
            "ms_median": float(np.median(step_ms[slot])),
            "ms_p95": float(np.percentile(step_ms[slot], 95)),
        }
        for name, controller, slot in zip(NAMES, (ego, opponent), slots)
    }
    return {
        "seed": seed,
        "ego_slot": ego_slot,
        "n_gates": n_total,
        "winner": winner,
        "collision": collision_time is not None,
        "collision_time": collision_time,
        "min_distance": min_distance,
        "gate_first": gate_first,
        **drones,
    }


def main(config: str, ego: str, opponent: str, seeds: str, out: str, max_time: str = "75"):
    """Fly every seed in both start orders and write the records to `out` after every race."""
    records = []
    for seed in map(int, seeds.split(",")):
        for ego_slot in (0, 1):
            records.append(fly(config, ego, opponent, seed, ego_slot, float(max_time)))
            Path(out).write_text(json.dumps(records))


if __name__ == "__main__":
    main(*sys.argv[1:7])
