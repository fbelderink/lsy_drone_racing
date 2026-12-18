"""Flight logs: what a controller records every step, and the flight's metadata.

A flight is stored as one compressed `.npz` file with four kinds of content:

- Steps: one array per field of the record type, stacked over time, e.g. `pos` with shape (T, 3).
  The record type is a dataclass: `StepRecord` holds what every controller can provide,
  subclasses such as `MPPIStepRecord` add a controller's internals.
- Events: arrays whose size varies, recorded only at some steps, e.g. the reference path's knots
  whenever the planner changes it. Event `name` is stored as `<name>/step` (E,), the step index of
  every event, `<name>/data` with the events concatenated along the first axis, and
  `<name>/offsets` (E + 1,), so that event i is `data[offsets[i]:offsets[i + 1]]`.
- Streams: time series on their own clock, not tied to the control steps, e.g. the drone's
  onboard telemetry. Field `f` of stream `name` is stored as `streams/<name>/<f>` (N,), every
  stream has a field `t` in the time of the steps' `t`.
- Metadata: a `FlightMeta` as JSON in `meta`, for the index of all flights.

Recording only appends small host-side objects, so it costs about a microsecond per step. All
conversion and file I/O happens in `save`, after the flight.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

SCHEMA_VERSION = 1


@dataclass(frozen=True, slots=True)
class StepRecord:
    """One control step of any controller.

    The state is the observation the action was computed from, so the dynamics of step k are
    `state[k], action[k] -> state[k + 1]` over `t[k + 1] - t[k]` seconds.
    """

    # Time in s of the observation: wall time (time.perf_counter) on the real drone, simulated
    # time in the simulation, which does not run in real time
    t: float
    # Observed state
    pos: NDArray  # (3,) position in m, world frame
    quat: NDArray  # (4,) orientation, xyzw
    vel: NDArray  # (3,) velocity in m/s, world frame
    ang_vel: NDArray  # (3,) angular velocity in rad/s, body frame
    # Applied command
    action: NDArray  # controller specific, e.g. (4,) [roll, pitch, yaw, thrust] in rad and N
    # Race state
    n_gates_passed: int
    gates_pos: NDArray  # (n_gates, 3) as observed: nominal until the gate is visited
    gates_quat: NDArray  # (n_gates, 4)
    gates_visited: NDArray  # (n_gates,) bool
    obstacles_pos: NDArray  # (n_obstacles, 3) as observed
    obstacles_visited: NDArray  # (n_obstacles,) bool
    compute_ms: float  # wall time in ms of compute_control

    @classmethod
    def base_fields(
        cls, t: float, obs: dict[str, NDArray], action: NDArray, compute_ms: float
    ) -> dict[str, Any]:
        """The fields of this class from an observation, for subclasses to extend."""
        return dict(
            t=t,
            pos=np.array(obs["pos"], dtype=np.float32),
            quat=np.array(obs["quat"], dtype=np.float32),
            vel=np.array(obs["vel"], dtype=np.float32),
            ang_vel=np.array(obs["ang_vel"], dtype=np.float32),
            action=np.array(action, dtype=np.float32),
            n_gates_passed=int(obs["n_gates_passed"]),
            gates_pos=np.array(obs["gates_pos"], dtype=np.float32),
            gates_quat=np.array(obs["gates_quat"], dtype=np.float32),
            gates_visited=np.array(obs["gates_visited"], dtype=bool),
            obstacles_pos=np.array(obs["obstacles_pos"], dtype=np.float32),
            obstacles_visited=np.array(obs["obstacles_visited"], dtype=bool),
            compute_ms=compute_ms,
        )


@dataclass(frozen=True, slots=True)
class MPPIStepRecord(StepRecord):
    """One control step of `AttitudeMPPI`, with its internal state."""

    # Prediction model state that is not observed
    thrust_est: float  # lagged collective thrust in N the step planned with
    dist: NDArray  # (3,) disturbance acceleration in m/s^2 the step planned with
    # Path tracking
    progress: float  # progress s in m on the current reference path
    # MPPI update
    ess: float  # effective sample size of the update
    lam: float  # softmin temperature of the update
    mean_path: NDArray  # (H + 1, 3) predicted positions of the updated nominal sequence


@dataclass(frozen=True, slots=True)
class L1MPPIStepRecord(MPPIStepRecord):
    """One control step of `AttitudeL1MPPI`: the MPPI internals plus the L1 augmentation's.

    The applied `action` is `u_mppi + u_l1`. The L1 values are zero while the drone is on the
    ground.
    """

    u_mppi: NDArray  # (4,) MPPI's command [roll, pitch, yaw, thrust] in rad and N
    u_l1: NDArray  # (4,) applied L1 compensation [roll, pitch, yaw, thrust] in rad and N
    u_l1_desired: NDArray  # (4,) L1 compensation before its caps and the action limits
    sigma_m: NDArray  # (4,) matched uncertainty [thrust (N), roll, pitch, yaw (rad)]
    sigma_um: NDArray  # (2,) unmatched force along the body x and y axes in N
    z_hat: NDArray  # (6,) observer state [vel (m/s, world frame), roll/pitch/yaw rates (rad/s)]


@dataclass
class FlightMeta:
    """Everything about a flight that does not change per step."""

    flight_id: str  # <drone_name>_<YYYYmmdd>_<HHMMSS>, also the file name
    source: Literal["sim", "real"]
    drone_name: str  # e.g. cf3
    drone_model: str  # e.g. cf21B_500
    controller: str  # controller file, e.g. attitude_mppi.py
    config: str  # race config file, e.g. real_track.toml
    # Resolved race config: env, sim, deploy and controller sections. The control frequency is
    # env.freq, the gate sequence env.track.gate_order (1-based, negative for a reverse pass)
    race_cfg: dict
    controller_cfg: dict  # resolved controller parameters
    start_time: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    git_commit: str = ""
    git_dirty: bool = False  # uncommitted changes in the working tree
    battery_vbat: float | None = None  # V, before arming (real flights only)
    battery_level: int | None = None  # %, before arming (real flights only)
    battery_mah: int | None = None  # capacity of the fitted battery, as given at deploy
    note: str = ""  # free text given at deploy, e.g. the state of the propellers
    # Outcome, filled in by `FlightLog.save`
    n_steps: int = 0
    duration: float = 0.0  # s from the first to the last step
    gates_passed: int = 0
    finished: bool = False  # all gates of the sequence passed
    end_reason: str = ""  # e.g. finished, crashed, timeout, interrupted, error: <message>
    schema_version: int = SCHEMA_VERSION


class FlightLog:
    """Records a flight's steps and events and saves them as one `.npz` file."""

    def __init__(self, meta: FlightMeta):
        """Start an empty log.

        Args:
            meta: The flight's metadata. The outcome fields are filled in by `save`.
        """
        self.meta = meta
        self._steps: list[StepRecord] = []
        self._events: dict[str, list[tuple[int, NDArray]]] = {}
        self._streams: dict[str, dict[str, NDArray]] = {}

    def __len__(self) -> int:
        """Number of recorded steps."""
        return len(self._steps)

    def append(self, record: StepRecord):
        """Record one step. All steps of a flight must have the same record type."""
        if self._steps and type(record) is not type(self._steps[0]):
            raise TypeError(f"Expected {type(self._steps[0]).__name__}, got {type(record)}")
        self._steps.append(record)

    def event(self, name: str, data: NDArray):
        """Record a variable-size array at the current step, e.g. new reference path knots."""
        self._events.setdefault(name, []).append((len(self._steps), np.array(data)))

    def stream(self, name: str, fields: dict[str, NDArray]):
        """Store a time series that is sampled independently of the control steps.

        Args:
            name: Name of the stream, e.g. `telemetry_thrust`.
            fields: Arrays of equal length (N,), one per field. Field `t` is required and must be in
                the time of the steps' `t`.
        """
        if "t" not in fields:
            raise ValueError(f"Stream {name} has no field t")
        lengths = {k: len(v) for k, v in fields.items()}
        if len(set(lengths.values())) > 1:
            raise ValueError(f"Fields of stream {name} differ in length: {lengths}")
        self._streams[name] = {k: np.asarray(v) for k, v in fields.items()}

    def save(
        self, directory: Path, end_reason: str = "", final_obs: dict[str, NDArray] | None = None
    ) -> Path | None:
        """Write the log to `<directory>/<date>/<flight_id>.npz`.

        The file is written to a temporary name and then renamed, so an interrupted save never
        leaves a truncated log behind.

        Args:
            directory: Root directory of the flight logs.
            end_reason: Why the flight ended, see `FlightMeta.end_reason`.
            final_obs: The observation after the last action. The steps hold the observations the
                actions were computed from, so without it the last transition is missing and a gate
                passed by the last action is not counted. It is stored as event `final_state`,
                (13,) [pos, quat, vel, ang_vel], unless the simulation moved the drone below the
                floor because it disabled it.

        Returns:
            The path of the saved file, or None if nothing was recorded.
        """
        if not self._steps:
            return None
        gates_passed = self._steps[-1].n_gates_passed
        if final_obs is not None:
            gates_passed = int(final_obs["n_gates_passed"])
            # The simulation moves a drone it disables (collision, out of the flight area, finished)
            # below the floor: that is no state the drone flew to, so it is not stored
            if final_obs["pos"][2] > -0.5:
                keys = ("pos", "quat", "vel", "ang_vel")
                final_state = np.concatenate([np.asarray(final_obs[k], np.float32) for k in keys])
                self._events["final_state"] = [(len(self._steps), final_state)]

        record_type = type(self._steps[0])
        arrays: dict[str, NDArray] = {
            f.name: np.stack([np.asarray(getattr(r, f.name)) for r in self._steps])
            for f in fields(record_type)
        }
        for name, events in self._events.items():
            arrays[f"{name}/step"] = np.array([step for step, _ in events], dtype=np.int64)
            arrays[f"{name}/data"] = np.concatenate([np.atleast_1d(d) for _, d in events])
            sizes = [len(np.atleast_1d(d)) for _, d in events]
            arrays[f"{name}/offsets"] = np.concatenate(([0], np.cumsum(sizes))).astype(np.int64)
        for name, stream in self._streams.items():
            for key, values in stream.items():
                arrays[f"streams/{name}/{key}"] = values

        meta = to_jsonable(asdict(self.meta))
        last = self._steps[-1]
        meta["n_steps"] = self.meta.n_steps = len(self._steps)
        meta["duration"] = self.meta.duration = float(last.t - self._steps[0].t)
        meta["gates_passed"] = self.meta.gates_passed = gates_passed
        n_gates_total = len(meta["race_cfg"]["env"]["track"]["gate_order"])
        meta["finished"] = self.meta.finished = gates_passed >= n_gates_total
        reason = end_reason or ("finished" if self.meta.finished else "")
        meta["end_reason"] = self.meta.end_reason = reason
        arrays["meta"] = np.array(json.dumps(meta))
        arrays["record_type"] = np.array(record_type.__name__)

        path = Path(directory) / self.meta.start_time[:10] / f"{self.meta.flight_id}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **arrays)
        tmp.replace(path)
        return path


def new_flight_log(
    config: Any,
    config_name: str,
    controller: Any,
    source: Literal["sim", "real"],
    drone_name: str,
    drone_model: str,
    run: int | None = None,
) -> FlightLog:
    """Create the log of a flight that starts now and attach it to the controller.

    Args:
        config: The resolved race config.
        config_name: File name of the race config.
        controller: The controller instance, see `Controller.log_step` and `Controller.log_config`.
        source: Whether the flight is simulated or real.
        drone_name: Name of the drone, e.g. cf3, or sim.
        drone_model: Drone model, e.g. cf21B_500.
        run: Index of the run, appended to the flight id to tell apart runs started within the same
            second, e.g. several simulated episodes.

    Returns:
        The log, also set as `controller.flight_log`.
    """
    now = datetime.now()
    flight_id = f"{drone_name}_{now:%Y%m%d_%H%M%S}" + (f"_r{run}" if run is not None else "")
    commit, dirty = git_state()
    meta = FlightMeta(
        flight_id=flight_id,
        source=source,
        drone_name=drone_name,
        drone_model=drone_model,
        controller=str(config.controller.file),
        config=config_name,
        race_cfg=to_jsonable(config),
        controller_cfg=to_jsonable(controller.log_config()),
        start_time=now.isoformat(timespec="seconds"),
        git_commit=commit,
        git_dirty=dirty,
    )
    log = FlightLog(meta)
    controller.flight_log = log
    return log


def end_reason(finished: bool, terminated: bool, truncated: bool, controller_finished: bool) -> str:
    """Why a flight loop stopped, from its last flags. See `FlightMeta.end_reason`."""
    if finished:
        return "finished"
    if truncated:
        return "timeout"
    if terminated:
        return "terminated"  # crash, out of bounds, or lost connection
    if controller_finished:
        return "controller_finished"
    return ""


@dataclass
class LoadedFlight:
    """A flight log read back by `load_flight`."""

    meta: dict  # the FlightMeta fields
    record_type: str  # name of the step record class
    steps: dict[str, NDArray]  # field name -> (T, ...) array
    events: dict[str, list[tuple[int, NDArray]]]  # name -> [(step index, data), ...]
    streams: dict[str, dict[str, NDArray]] = field(default_factory=dict)  # name -> field -> (N,)


def load_flight(path: Path) -> LoadedFlight:
    """Read a flight log written by `FlightLog.save`."""
    with np.load(path, allow_pickle=False) as f:
        meta = json.loads(str(f["meta"]))
        record_type = str(f["record_type"])
        steps, events, streams = {}, {}, {}
        for key in f.files:
            if key in ("meta", "record_type"):
                continue
            if key.startswith("streams/"):
                _, name, field_name = key.split("/", 2)
                streams.setdefault(name, {})[field_name] = f[key]
            elif "/" not in key:
                steps[key] = f[key]
            elif key.endswith("/step"):
                name = key[: -len("/step")]
                idx, data, offsets = f[key], f[f"{name}/data"], f[f"{name}/offsets"]
                events[name] = [
                    (int(i), data[offsets[j] : offsets[j + 1]]) for j, i in enumerate(idx)
                ]
    return LoadedFlight(
        meta=meta, record_type=record_type, steps=steps, events=events, streams=streams
    )


def to_jsonable(obj: Any) -> Any:
    """Convert configs to plain JSON types: ConfigDicts, dataclasses, numpy values and paths.

    Anything else that JSON cannot store is kept as its string representation.
    """
    if hasattr(obj, "to_dict"):  # ml_collections.ConfigDict
        obj = obj.to_dict()
    elif is_dataclass(obj) and not isinstance(obj, type):
        obj = asdict(obj)
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    return str(obj)


def git_state(repo: Path | None = None) -> tuple[str, bool]:
    """Commit hash of HEAD and whether the working tree has uncommitted changes.

    Returns ("", False) outside of a git repository or without git.
    """
    cwd = repo or Path(__file__).parent
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True, text=True, check=True
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return "", False
    return commit, bool(status.strip())
