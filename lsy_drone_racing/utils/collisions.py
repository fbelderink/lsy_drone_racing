"""Find the collisions of a recorded flight from its states and the track's collision geometry.

The simulation detects contacts with MuJoCo, but only reports them as `terminated`, and the real
environment does not detect them at all. This module checks every recorded state with MuJoCo against
the collision geometry of the race environment, built the same way the environment builds it: the
drone's collision box (the race environment enables box instead of sphere collision), the gates'
frames and stands (without the stands that the environment removes from stacked gates), the obstacle
capsules and the floor, plus the limits of the flight area. It works the same for simulated and real
flights.

The states are samples at the control frequency, so a contact shorter than a step can be missed.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

import crazyflow
import mujoco
import numpy as np
from ml_collections import ConfigDict
from scipy.spatial.transform import Rotation as R

from lsy_drone_racing.envs.race_core import RaceCoreEnv

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from lsy_drone_racing.utils.flight_log import LoadedFlight

CRAZYFLOW = Path(crazyflow.__file__).parent
DRONE_GEOM = "col_box"  # race_core.py enables box collision (crazyflow's use_box_collision)
# Flight area of the simulation (race_core.py), leaving it terminates the episode. The real
# environment uses the track's safety limits instead.
SIM_POS_LIMIT_LOW = np.array([-3.0, -3.0, 0.0])
SIM_POS_LIMIT_HIGH = np.array([3.0, 3.0, 2.5])
TAKEOFF_HEIGHT = 0.2  # m above the start, from which on touching the floor counts as collision
# The simulation moves disabled drones to z = -1 (race_core._warp_disabled_drones). A final state
# below this height is that, not a state the drone flew to.
FINAL_STATE_MIN_Z = -0.5
# The extrapolated final step ignores the acceleration within the step, so objects this close to it
# also count as contact. A crash's object is typically within 1 cm of the extrapolated path.
ESTIMATE_TOLERANCE = 0.03
SEARCH_DISTANCE = 0.1  # m, larger distances are not computed exactly: no contact anyway


@dataclass(frozen=True)
class Contact:
    """The drone touching an object, or leaving the flight area, at one recorded state."""

    step: int  # index of the state; n_steps is the final state after the last action
    kind: str  # gate, obstacle, floor or bounds
    index: int  # index of the gate or obstacle, -1 for floor and bounds
    # Penetration in m, > 0. For an estimated contact it can be down to -ESTIMATE_TOLERANCE: the
    # gap between the extrapolated state and the object
    depth: float
    # The state was not recorded but extrapolated from the last one, see `find_contacts`
    estimated: bool = False

    @property
    def label(self) -> str:
        """Short description, e.g. 'gate 2'."""
        label = f"{self.kind} {self.index}" if self.index >= 0 else self.kind
        return label + (" (estimated)" if self.estimated else "")


def find_contacts(flight: LoadedFlight) -> list[Contact]:
    """Every recorded state in contact, including the final state after the last action.

    The simulation moves a drone it disables (collision, leaving the area, or finishing) below the
    floor, so the final state of such a flight is not stored, see `FlightLog.save`. The final step
    is then extrapolated from the last recorded state with its velocity, and contacts found there
    are marked as estimated: in the simulation, this is where a crash is detected.

    Returns:
        The contacts ordered by step. A state can have several, e.g. a gate and the floor.
    """
    s = flight.steps
    n = len(s["t"])
    new_pos, new_quat, new_estimated = final_pose(flight)
    if new_estimated:  # sampled within the step, so a thin bar is not jumped over
        fractions = np.linspace(0.25, 1.0, 4)[:, None]
        new_pos = s["pos"][-1] + fractions * (new_pos - s["pos"][-1])
    else:
        new_pos = new_pos[None]
    new_quat = np.repeat(new_quat[None], len(new_pos), axis=0)
    steps = np.concatenate([np.arange(n), np.full(len(new_pos), n)])
    estimated = np.concatenate([np.zeros(n, dtype=bool), np.full(len(new_pos), new_estimated)])
    pos, quat = np.concatenate([s["pos"], new_pos]), np.concatenate([s["quat"], new_quat])
    # The track of the final state is the one last observed
    last = np.concatenate([np.arange(n), np.full(len(new_pos), n - 1)])
    gates_pos, gates_quat = s["gates_pos"][last], s["gates_quat"][last]
    obstacles_pos = s["obstacles_pos"][last]
    n_gates, n_obstacles = gates_pos.shape[1], obstacles_pos.shape[1]
    # MuJoCo orders quaternions scalar first
    quat = R.from_quat(quat).as_quat(scalar_first=True)
    gates_quat = R.from_quat(gates_quat.reshape(-1, 4)).as_quat(scalar_first=True)
    gates_quat = gates_quat.reshape(len(pos), n_gates, 4)

    track = flight.meta["race_cfg"]["env"]["track"]
    scene = _scene(flight.meta["drone_model"], json.dumps(track, sort_keys=True))
    model, data = scene.model, mujoco.MjData(scene.model)
    gap = np.empty((len(pos), len(scene.objects)))  # distance to every gate, obstacle, the floor
    for i in range(len(pos)):
        data.mocap_pos[scene.drone_mocap], data.mocap_quat[scene.drone_mocap] = pos[i], quat[i]
        data.mocap_pos[scene.gates_mocap], data.mocap_quat[scene.gates_mocap] = (
            gates_pos[i],
            gates_quat[i],
        )
        data.mocap_pos[scene.obstacles_mocap] = obstacles_pos[i]  # obstacles are not rotated
        mujoco.mj_kinematics(model, data)
        for j, geoms in enumerate(scene.objects):
            gap[i, j] = min(
                mujoco.mj_geomDistance(model, data, scene.drone, g, SEARCH_DISTANCE, None)
                for g in geoms
            )
    # Before takeoff the drone stands on the floor, slightly below z = 0
    airborne = np.maximum.accumulate(pos[:, 2]) > pos[0, 2] + TAKEOFF_HEIGHT
    gap[~airborne, -1] = np.inf
    if flight.meta["source"] == "real":
        low, high = (
            np.array(track["safety_limits"][k]) for k in ("pos_limit_low", "pos_limit_high")
        )
    else:
        low, high = SIM_POS_LIMIT_LOW, SIM_POS_LIMIT_HIGH
    outside = np.concatenate([low - pos, pos - high], axis=1)
    outside[~airborne, 2] = 0.0
    kinds = [("gate", g) for g in range(n_gates)] + [("obstacle", o) for o in range(n_obstacles)]
    depths = [(kind, index, -gap[:, j]) for j, (kind, index) in enumerate([*kinds, ("floor", -1)])]
    depths.append(("bounds", -1, outside.max(axis=1)))

    contacts = []
    threshold = np.where(estimated, -ESTIMATE_TOLERANCE, 0.0)
    for kind, index, depth in depths:
        for k in np.unique(steps[depth > threshold]):
            at_step = steps == k
            contacts.append(
                Contact(
                    int(k), kind, index, float(depth[at_step].max()), bool(estimated[at_step][0])
                )
            )
    return sorted(contacts, key=lambda c: (c.step, c.kind, c.index))


def final_pose(flight: LoadedFlight) -> tuple[NDArray, NDArray, bool]:
    """Position, quaternion (xyzw) and whether it is estimated, of the state after the last action.

    The recorded final state if the log has one, else extrapolated from the last recorded state
    with its velocity over one step, keeping its attitude.
    """
    s = flight.steps
    final = flight.events.get("final_state")
    if final and final[0][1][2] > FINAL_STATE_MIN_Z:
        return final[0][1][:3], final[0][1][3:7], False
    dt = float(np.median(np.diff(s["t"]))) if len(s["t"]) > 1 else 0.02
    return s["pos"][-1] + dt * s["vel"][-1], s["quat"][-1], True


def collisions(contacts: list[Contact]) -> list[Contact]:
    """The first state of every collision: contacts with an object untouched at the step before."""
    touching: dict[int, set[tuple[str, int]]] = {}
    for c in contacts:
        touching.setdefault(c.step, set()).add((c.kind, c.index))
    return [c for c in contacts if (c.kind, c.index) not in touching.get(c.step - 1, set())]


@dataclass(frozen=True)
class _Scene:
    model: mujoco.MjModel
    drone: int  # geom id of the drone's collision box
    objects: list[list[int]]  # colliding geom ids of every gate, every obstacle, then the floor
    drone_mocap: int  # mocap index of the drone
    gates_mocap: list[int]  # mocap indices of the gates
    obstacles_mocap: list[int]  # mocap indices of the obstacles


@cache
def _scene(drone_model: str, track_json: str) -> _Scene:
    """The race environment's MuJoCo scene with only the drone's collision box as drone.

    Built like the environment: crazyflow's scene (the floor) and the track added by the env's own
    `RaceCoreEnv._load_track_into_sim`, which removes the stands of stacked gates. The drone is a
    mocap body with a copy of its collision box, without the meshes of the full drone model.

    Args:
        drone_model: Name of the crazyflow drone model.
        track_json: The track config as JSON, hashable for the cache.
    """
    spec = mujoco.MjSpec.from_file(str(CRAZYFLOW / "scene.xml"))
    spec.copy_during_attach = True  # as crazyflow's Sim: attach every gate from one spec
    drone_box = mujoco.MjSpec.from_file(str(CRAZYFLOW / "drones" / f"{drone_model}.xml"))
    drone_box = drone_box.geom(DRONE_GEOM)
    drone = spec.worldbody.add_body(name="drone", mocap=True)
    drone.add_geom(
        name=DRONE_GEOM,
        type=drone_box.type,
        size=drone_box.size,
        pos=drone_box.pos,
        quat=drone_box.quat,
    )
    track = ConfigDict(json.loads(track_json))
    # The method needs only these attributes of the env: its sim's spec, and the gate and obstacle
    # models. The MJX model it builds at the end is not needed here.
    env = SimpleNamespace(
        sim=SimpleNamespace(spec=spec, build_mjx=lambda: None),
        gate_spec_path=RaceCoreEnv.gate_spec_path,
        obstacle_spec_path=RaceCoreEnv.obstacle_spec_path,
    )
    RaceCoreEnv._load_track_into_sim(env, track)
    model = spec.compile()

    def body(name: str) -> int:
        return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)

    def colliding_geoms(name: str) -> list[int]:
        geoms = np.flatnonzero(model.geom_bodyid == body(name))
        return [int(g) for g in geoms if model.geom_contype[g] or model.geom_conaffinity[g]]

    gates, obstacles = range(len(track.gates)), range(len(track.obstacles))
    objects = [colliding_geoms(f"gate:{i}") for i in gates]
    objects += [colliding_geoms(f"obstacle:{i}") for i in obstacles]
    objects.append([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")])
    return _Scene(
        model,
        drone=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, DRONE_GEOM),
        objects=objects,
        drone_mocap=int(model.body_mocapid[body("drone")]),
        gates_mocap=[int(model.body_mocapid[body(f"gate:{i}")]) for i in gates],
        obstacles_mocap=[int(model.body_mocapid[body(f"obstacle:{i}")]) for i in obstacles],
    )
