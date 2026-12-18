"""Explore flight logs interactively in the Rerun viewer.

The 3D view and the plots share one timeline: scrub through the flight to see what the drone did,
what it observed of the track, and what the controller planned at that moment. Several logs can be
opened at once to compare flights; their times start at 0 each.

Run as:

    $ python scripts/logging/view_log.py                         # latest log in logs/flights
    $ python scripts/logging/view_log.py <log.npz> [<log.npz> ...]
    $ python scripts/logging/view_log.py <log.npz> --save out.rrd  # write a file instead, open it
                                                                    # later with `rerun out.rrd`
    $ python scripts/logging/view_log.py --renderer gl             # OpenGL instead of Vulkan

If the viewer crashes with "Parent device is lost" (a GPU hang, seen with Vulkan on Intel graphics
under Wayland), use `--renderer gl`, or `rerun --renderer gl out.rrd` for a saved recording.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import TYPE_CHECKING

import crazyflow  # noqa: F401, configures scipy, so it must be imported before it
import fire
import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from scipy.spatial.transform import Rotation as R

from lsy_drone_racing.control.utils.utils import drone_collision_box, gate_geometry, obstacle_radius
from lsy_drone_racing.utils.collisions import collisions, final_pose, find_contacts
from lsy_drone_racing.utils.flight_log import load_flight
from lsy_drone_racing.utils.l1_analysis import measured_thrust_offset

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from lsy_drone_racing.utils.collisions import Contact
    from lsy_drone_racing.utils.flight_log import LoadedFlight

ROOT = Path(__file__).parents[2]
TIMELINE = "flight_time"

# Colors (RGB)
FLOWN = (31, 119, 180)
PLANNED = (255, 127, 14)
REFERENCE = (150, 150, 150)
GATE_NOMINAL = (170, 140, 200)
GATE_OBSERVED = (148, 103, 189)
OBSTACLE_NOMINAL = (120, 120, 120)
OBSTACLE_OBSERVED = (30, 30, 30)
START, END = (44, 160, 44), (214, 39, 40)
COLLISION = (230, 0, 0)

# Plots: name -> series (label, recorded field, value from the field's (T, ...) array). A series
# is skipped when its field was not recorded, e.g. the MPPI internals of another controller.
PLOTS = {
    "speed": [("speed [m/s]", "vel", lambda a: np.linalg.norm(a, axis=-1))],
    "height": [("z [m]", "pos", lambda a: a[:, 2])],
    "attitude command": [
        ("roll [rad]", "action", lambda a: a[:, 0]),
        ("pitch [rad]", "action", lambda a: a[:, 1]),
        ("yaw [rad]", "action", lambda a: a[:, 2]),
    ],
    "thrust": [
        ("command [N]", "action", lambda a: a[:, 3]),
        ("estimate [N]", "thrust_est", lambda a: a),
    ],
    "disturbance": [(f"{c} [m/s²]", "dist", lambda a, i=i: a[:, i]) for i, c in enumerate("xyz")],
    "mppi": [("ESS", "ess", lambda a: a), ("lambda", "lam", lambda a: a)],
    # L1 augmentation (attitude_l1_mppi*.py): u_* are [roll, pitch, yaw, thrust], sigma_m is
    # [thrust, roll, pitch, yaw]. The thrust plot also gets the offset measured by the IMU, see
    # `L1_MEASURED_OFFSET`
    "L1 thrust": [
        ("MPPI command [N]", "u_mppi", lambda a: a[:, 3]),
        ("L1 applied [N]", "u_l1", lambda a: a[:, 3]),
        ("L1 before limits [N]", "u_l1_desired", lambda a: a[:, 3]),
        ("estimated offset [N]", "sigma_m", lambda a: a[:, 0]),
    ],
    "L1 angle compensation": [
        (f"{c} [rad]", "u_l1", lambda a, i=i: a[:, i])
        for i, c in enumerate(("roll", "pitch", "yaw"))
    ],
    "L1 angle offset": [
        (f"{c} [rad]", "sigma_m", lambda a, i=i: a[:, i + 1])
        for i, c in enumerate(("roll", "pitch", "yaw"))
    ],
    "L1 side force": [
        (f"body {c} [N]", "sigma_um", lambda a, i=i: a[:, i]) for i, c in enumerate("xy")
    ],
    "compute": [("compute [ms]", "compute_ms", lambda a: a)],
    "progress": [
        ("progress [m]", "progress", lambda a: a),
        ("gates passed", "n_gates_passed", lambda a: a),
    ],
}
# Series of the "L1 thrust" plot computed from the onboard telemetry of lab flights
L1_MEASURED_OFFSET = "offset from IMU [N]"


def main(
    *paths: str, log_dir: str = "logs/flights", save: str | None = None, renderer: str | None = None
):
    """Open flight logs in the Rerun viewer.

    Args:
        paths: Flight logs. None opens the most recent log in `log_dir`.
        log_dir: Directory of the flight logs, relative to the repository root.
        save: Write the recording to this `.rrd` file instead of opening the viewer.
        renderer: Graphics backend of the viewer, "vulkan" (Rerun's default on Linux) or "gl".
            Applies only to a viewer started by this call, not to one that is already running.
    """
    if renderer is not None:
        os.environ["WGPU_BACKEND"] = renderer  # read by the viewer process that rr.init spawns
    files = [Path(p) for p in paths] or [_latest_log(ROOT / log_dir)]
    flights = [load_flight(f) for f in files]
    ids = [f.meta["flight_id"] for f in flights]

    blueprint = _blueprint(ids, flights)
    rr.init("flight_logs", spawn=save is None)
    if save is not None:
        rr.save(save)
    # Made active explicitly: the viewer keeps the layout of the app's last session if it was
    # edited, and that one shows only the flights of that session, as the views select flight ids
    rr.send_blueprint(blueprint, make_active=True, make_default=True)

    for flight in flights:
        _log_flight(flight, prefix=flight.meta["flight_id"], compare=len(flights) > 1)
    if save is not None:
        print(f"Saved to {save}, open with: rerun {save}")


def _latest_log(directory: Path) -> Path:
    logs = sorted(directory.glob("*/*.npz"), key=lambda p: p.stat().st_mtime)
    if not logs:
        raise FileNotFoundError(f"No flight logs in {directory}")
    return logs[-1]


def _blueprint(ids: list[str], flights: list[LoadedFlight]) -> rrb.Blueprint:
    """3D view on the left, the plots on the right, the flight's summary below the 3D view."""
    recorded = set.union(*(set(f.steps) for f in flights))
    plots = []
    for name, series in PLOTS.items():
        if not any(field in recorded for _, field, _ in series):
            continue
        contents = [f"+ /{fid}/plots/{_entity(name)}/**" for fid in ids]
        plots.append(rrb.TimeSeriesView(name=name, contents=contents))
    world = rrb.Spatial3DView(name="world", contents=[f"+ /{fid}/world/**" for fid in ids])
    summary = rrb.TextDocumentView(name="summary", contents=[f"+ /{fid}/summary" for fid in ids])
    return rrb.Blueprint(
        rrb.Horizontal(
            rrb.Vertical(world, summary, row_shares=[5, 1]), rrb.Grid(*plots), column_shares=[3, 2]
        ),
        collapse_panels=True,
    )


def _log_flight(flight: LoadedFlight, prefix: str, compare: bool):
    s, meta = flight.steps, flight.meta
    t = s["t"] - s["t"][0]
    times = rr.TimeColumn(TIMELINE, duration=t)
    # The state after the last action: one step after the last recorded one
    end_pos, end_quat, end_estimated = final_pose(flight)
    t_end = t[-1] + (float(np.median(np.diff(t))) if len(t) > 1 else 0.02)
    flown = np.concatenate([s["pos"], end_pos[None]])
    hits = collisions(find_contacts(flight))

    rr.log(
        f"{prefix}/summary",
        rr.TextDocument(_summary(meta, hits, np.append(t, t_end)), media_type="text/markdown"),
        static=True,
    )

    # Time series, sent as whole columns
    for name, series in PLOTS.items():
        for label, field, fn in series:
            if field not in s:
                continue
            values = np.asarray(fn(s[field]), dtype=np.float64)
            path = f"{prefix}/plots/{_entity(name)}/{_entity(label.split(' [')[0])}"
            series_name = f"{prefix}: {label}" if compare else label
            rr.log(path, rr.SeriesLines(names=series_name), static=True)
            rr.send_columns(path, indexes=[times], columns=rr.Scalars.columns(scalars=values))
    measured = measured_thrust_offset(flight)
    if measured is not None:
        path = f"{prefix}/plots/{_entity('L1 thrust')}/{_entity(L1_MEASURED_OFFSET.split(' [')[0])}"
        series_name = f"{prefix}: {L1_MEASURED_OFFSET}" if compare else L1_MEASURED_OFFSET
        rr.log(path, rr.SeriesLines(names=series_name), static=True)
        rr.send_columns(path, indexes=[times], columns=rr.Scalars.columns(scalars=measured))

    # Static 3D: the whole flown path including the final state, start and end
    world = f"{prefix}/world"
    rr.log(f"{world}/flown", rr.LineStrips3D([flown], colors=[FLOWN], radii=0.004), static=True)
    end_label = (meta["end_reason"] or "end") + (" (estimated)" if end_estimated else "")
    rr.log(
        f"{world}/start_end",
        rr.Points3D(flown[[0, -1]], colors=[START, END], radii=0.03, labels=["start", end_label]),
        static=True,
    )

    # Drone pose over time, with a body box and its axes attached
    rr.send_columns(
        f"{world}/drone",
        indexes=[rr.TimeColumn(TIMELINE, duration=np.append(t, t_end))],
        columns=rr.Transform3D.columns(
            translation=flown, quaternion=np.concatenate([s["quat"], end_quat[None]])
        ),
    )
    rr.set_time(TIMELINE, duration=0.0)
    # The drone's collision box, the size it collides with in the simulation
    box = drone_collision_box(meta["drone_model"])
    rr.log(f"{world}/drone/body", rr.Boxes3D(half_sizes=[box], colors=[FLOWN]))
    rr.log(
        f"{world}/drone/axes",
        rr.Arrows3D(vectors=np.eye(3) * 0.12, colors=[(255, 0, 0), (0, 200, 0), (0, 0, 255)]),
        static=True,
    )

    # Track as observed: logged at the first step and whenever a gate or obstacle moves
    gate_geom, obstacle_r = gate_geometry(), obstacle_radius()
    changed = np.ones(len(t), dtype=bool)
    changed[1:] = (
        np.any(s["gates_pos"][1:] != s["gates_pos"][:-1], axis=(1, 2))
        | np.any(s["gates_visited"][1:] != s["gates_visited"][:-1], axis=1)
        | np.any(s["obstacles_pos"][1:] != s["obstacles_pos"][:-1], axis=(1, 2))
        | np.any(s["obstacles_visited"][1:] != s["obstacles_visited"][:-1], axis=1)
    )
    for k in np.flatnonzero(changed):
        rr.set_time(TIMELINE, duration=float(t[k]))
        strips = _gate_frames(s["gates_pos"][k], s["gates_quat"][k], gate_geom)
        # Two strips per gate (inner and outer edge of the frame), labelled once
        visited = np.repeat(s["gates_visited"][k], 2)
        colors = [GATE_OBSERVED if v else GATE_NOMINAL for v in visited]
        labels = [f"gate {i // 2}" if i % 2 == 0 else "" for i in range(len(visited))]
        rr.log(
            f"{world}/gates",
            rr.LineStrips3D(strips, colors=colors, radii=0.008, labels=labels, show_labels=False),
        )
        poles = [[(p[0], p[1], 0.0), tuple(p)] for p in s["obstacles_pos"][k]]
        colors = [OBSTACLE_OBSERVED if v else OBSTACLE_NOMINAL for v in s["obstacles_visited"][k]]
        rr.log(f"{world}/obstacles", rr.LineStrips3D(poles, colors=colors, radii=obstacle_r))

    _log_collisions(world, flight, hits, flown, np.append(t, t_end))

    # Reference path, whenever the planner changed it
    for k, ref in flight.events.get("reference_path", []):
        rr.set_time(TIMELINE, duration=float(t[min(k, len(t) - 1)]))
        rr.log(f"{world}/reference", rr.LineStrips3D([ref[:, :3]], colors=[REFERENCE], radii=0.005))

    # What the controller planned at every step
    if "mean_path" in s:
        for k in range(len(t)):
            rr.set_time(TIMELINE, duration=float(t[k]))
            rr.log(
                f"{world}/planned",
                rr.LineStrips3D([s["mean_path"][k]], colors=[PLANNED], radii=0.006),
            )


def _log_collisions(
    world: str, flight: LoadedFlight, hits: list[Contact], path: NDArray, t: NDArray
):
    """Mark every collision in red: the drone and the object it hit, from the collision on.

    A labelled marker where it happened is shown over the whole flight.

    Args:
        world: Entity path of the flight's 3D scene.
        flight: The flight.
        hits: Its collisions, see `lsy_drone_racing.utils.collisions`.
        path: Positions of every step and the final state, (n_steps + 1, 3).
        t: Times of every step and the final state.
    """
    if not hits:
        return
    s = flight.steps
    labels = [f"{c.label} at {t[c.step]:.2f} s" for c in hits]
    rr.log(
        f"{world}/collisions",
        rr.Points3D([path[c.step] for c in hits], colors=[COLLISION], radii=0.04, labels=labels),
        static=True,
    )
    gate_geom, obstacle_r = gate_geometry(), obstacle_radius()
    for c in hits:
        rr.set_time(TIMELINE, duration=float(t[c.step]))
        rr.log(f"{world}/drone/body", rr.Boxes3D.from_fields(colors=[COLLISION]))
        k = min(c.step, len(s["t"]) - 1)  # the track as last observed
        if c.kind == "gate":
            frame = _gate_frames(
                s["gates_pos"][k][[c.index]], s["gates_quat"][k][[c.index]], gate_geom
            )
            entity = f"{world}/collided/gate_{c.index}"
            rr.log(entity, rr.LineStrips3D(frame, colors=[COLLISION], radii=0.012))
        elif c.kind == "obstacle":
            p = s["obstacles_pos"][k][c.index]
            pole = [[(p[0], p[1], 0.0), tuple(p)]]
            entity = f"{world}/collided/obstacle_{c.index}"
            rr.log(entity, rr.LineStrips3D(pole, colors=[COLLISION], radii=obstacle_r * 1.3))


def _entity(name: str) -> str:
    """A display name as entity path part: Rerun paths must not contain whitespace."""
    return name.replace(" ", "_")


def _gate_frames(pos: NDArray, quat: NDArray, geom: object) -> list[NDArray]:
    """Inner and outer square of every gate's frame in the world, two closed strips per gate.

    The gate's opening lies in its local y-z plane, its normal is the local x-axis.
    """
    square = np.array([[0, -1, -1], [0, 1, -1], [0, 1, 1], [0, -1, 1], [0, -1, -1]], dtype=float)
    strips = []
    for p, q in zip(pos, quat):
        for half_width in (geom.inner, geom.outer):
            strips.append(p + R.from_quat(q).apply(square * half_width))
    return strips


def _summary(meta: dict, hits: list[Contact], t: NDArray) -> str:
    n_gates = len(meta["race_cfg"]["env"]["track"]["gate_order"])
    battery = (
        f"{meta['battery_level']} % ({meta['battery_vbat']:.2f} V)"
        if meta.get("battery_level") is not None
        else "-"
    )
    if meta.get("battery_mah") is not None:
        battery = f"{meta['battery_mah']} mAh, {battery}"
    note = [f"- note: {meta['note']}"] if meta.get("note") else []
    dirty = " (uncommitted changes)" if meta["git_dirty"] else ""
    return "\n".join(
        [
            f"**{meta['flight_id']}**: {meta['end_reason'] or '?'}, "
            f"{meta['gates_passed']}/{n_gates} gates in {meta['duration']:.2f} s",
            "",
            f"- {meta['source']}, {meta['drone_name']} ({meta['drone_model']}), battery {battery}",
            f"- {meta['config']}, {meta['controller']}, git {meta['git_commit'][:10]}{dirty}",
            f"- started {meta['start_time']}",
            *note,
            "- collisions: "
            + (", ".join(f"{c.label} at {t[c.step]:.2f} s" for c in hits) or "none"),
            "",
            "<details><summary>controller config</summary>",
            "",
            f"```json\n{json.dumps(meta['controller_cfg'], indent=2)}\n```",
            "</details>",
        ]
    )


if __name__ == "__main__":
    fire.Fire(main)
