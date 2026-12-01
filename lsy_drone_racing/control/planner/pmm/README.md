# PMM planner (experiment)

> **TL;DR**
>
> 1. **Geometry:** as a path for the MPPI controller, the minimum-time point-mass (PMM) trajectory
>    gives only a small gain over the spline planner: 0.17 s per lap (9.70 s instead of 9.87 s).
> 2. **Replacing the spline planner:** no. With poses revealed during the flight, PMM's path misses
>    unrevealed poles too narrowly and replans take up to 364 ms. Switching from the spline to PMM
>    once all poses are revealed gains at most ~0.1 s over 23 gate passes and nothing measurable
>    over 11; handing PMM the spline's repaired points as exact waypoints even costs up to 2 s.
> 3. **Velocity profile:** PMM's own time is 1.9 s shorter than what the MPPI flies on its path, but
>    that plan is not flyable by a quadrotor: it needs full thrust almost always, thrust pointing
>    downward 11% of the time and instant switches of the thrust direction.
>
> The spline planner stays.

## What is here

- `plan_pmm` (`pmm.py`): pybind11 binding of the PMM planner by Teissing et al., "Real-Time
  Planning of Minimum-Time Trajectories for Agile UAV Flight", RA-L 2024
  (`third_party/pmm_uav_planner`). Waypoints in, minimum-time point-mass trajectory out, thrust
  limited in norm. About 1 ms for 5 waypoints. Built by `tools/setup_pmm.sh` on pixi activation.
- `PMMPlanner` (`../pmm_planner.py`): high level planner with the spline planner's interface. One
  PMM trajectory per gate, chained, each ending at the gate's center with the velocity along its
  normal; turnarounds where the next gate lies behind; collisions with frames and poles repaired
  by inserting pushed-out waypoints. Converted into a `ProgressReference`, the timed trajectory is
  kept in `PMMPlanner.trajectory`. Plans in 50–70 ms.
- `HybridPlanner` (`../hybrid_planner.py`): the experiment of question 2, kept for traceability and
  not used by a controller. Spline planner until all poses are revealed, then one switch to PMM.

All runs below in simulation, MPPI controller (`attitude_mppi.py`), `real_track_shorter.toml` (11
gate passes) unless stated otherwise. PMM uses the drone's full thrust (18.4 m/s²) and a speed limit
of 11 m/s.

## 1. What can we gain from the geometry of the PMM path?

**Little: 0.17 s per lap.** Gate and obstacle randomization off, same seeds for both planners,
the whole race on the respective path:

| seed | spline planner | PMM planner |
| --- | --- | --- |
| 1 | 9.90 s | 9.64 s |
| 2 | 9.78 s | 9.50 s |
| 3 | 9.94 s | 9.96 s |
| **mean** | **9.87 s**, 28.5 m path | **9.70 s** (−0.17 s), 28.4 m path |

The paths are about as long, and the drone flies both at 2.7–2.8 m/s on average: the MPPI uses
only the path's geometry and chooses its speed itself. With randomization on and all poses known
from the start (seed 1), the picture is the same: 9.84 s on the spline path, 9.76 s on the PMM path
(see question 3).

![Planned paths](figures/planned_paths.png)

**Gates must be crossed along their normal.** PMM fixes positions at its waypoints, velocities only
at a trajectory's start and end. The first version put waypoints before, at and after every gate
(0.3 m apart): arriving from the side, the path crossed gate 3 at an angle, and the collision repair
turned that into a hook, in every lap. Chaining one trajectory per gate, ending along the gate's
normal, removes it. The old version was 3 m longer and flew 0.42 s slower than the spline.

![Gate 3 crossing](figures/gate3_crossing.png)

## 2. Can we replace the spline planner by the PMM planner?

**No.** Neither from the start, while poses are revealed, nor by switching once they are known.

**From the start, with poses revealed during the flight.** `real_track.toml` (23 gate passes),
randomization on, `PMMPlanner` instead of the spline planner:

| seed | spline planner | PMM planner |
| --- | --- | --- |
| 1 | 20.34 s | 19.76 s |
| 2 | 20.72 s | crash (pole, after 1 pass) |
| 3 | crash (pole, 19 passes) | 21.10 s |
| replans per flight, longest | 6–7, up to 83 ms | 4–7, up to 364 ms |

PMM's path avoids an unrevealed pole only at its nominal position, by the collision clearance
(0.13 m). On seed 2 the true pole stood 0.16 m off towards the path and was revealed 0.62 m before
it; the replanned path cleared it, but the drone, faster on PMM's path, did not get around in time.
The spline path does not avoid unrevealed poles at all; there the MPPI's inflated obstacle cost
keeps the drone away (0.123 m on seed 2, contact at 0.101 m). For the first lap, PMM would need the
same inflation of unrevealed poles, and its replans block the control loop for up to 18 control
steps on the real drone (the simulation waits for them).

**Switching to PMM once all poses are revealed.** `HybridPlanner` (`../hybrid_planner.py`): the
spline planner with its collision repair until all gates and obstacles are revealed (after 4–5 gate
passes), then one switch to PMM from the drone's current state, planned in 56–200 ms. PMM gets
either the spline's repaired points as waypoints or only the gates (repairing itself).
Randomization on, same seeds; identical to the spline flight until the switch.

| track, seed | spline only | hybrid, spline's repaired points | hybrid, gates only |
| --- | --- | --- | --- |
| `real_track.toml` (23 passes), 1 | 20.34 s | 22.32 s (+1.98 s) | 20.28 s (−0.06 s) |
| `real_track.toml`, 2 | 20.72 s | crash (pole, 17 passes) | 20.56 s (−0.16 s) |
| `real_track.toml`, 3 | crash (pole, 19 passes) | 22.70 s | 20.88 s |
| `real_track_shorter.toml` (11 passes), 1 | 10.18 s | 10.14 s (−0.04 s) | 10.28 s (+0.10 s) |
| `real_track_shorter.toml`, 2 | 10.26 s | 10.26 s (±0.00 s) | 10.20 s (−0.06 s) |
| `real_track_shorter.toml`, 3 | 10.28 s | 10.38 s (+0.10 s) | 10.42 s (+0.14 s) |

- *With the spline's repaired points* it gets slower: PMM has to pass every waypoint exactly and
  brakes for each of them. With the 1–2 repaired points of the short track that costs nothing, with
  the 4–17 of the long track up to 2 s. What the repaired points carry is the side an obstacle is
  passed on, not a position the path must hit.
- *With the gates only*, the long track gets slightly faster (−0.06 s and −0.16 s, and seed 3
  finishes where the spline crashed). PMM's own path is the one from question 1, a little faster per
  lap (mean speed 2.79 instead of 2.70 m/s here). After the switch it is flown for the remaining
  18–19 of 23 gate passes on the long track, but only 6–7 of 11 on the short one, so its small gain per
  lap adds up to ~0.1 s on the long track and stays within the seeds' spread of about ±0.15 s on
  the short one.

## 3. What can we gain from the velocity profile of PMM?

**PMM's own time is not reachable.** Seed 1 with randomization on, time until the last gate is
passed:

| | race time |
| --- | --- |
| flown, spline planner, poses revealed during the flight | 10.18 s |
| flown, spline planner, all poses known from the start | 9.84 s |
| flown, PMM planner, all poses known from the start | 9.76 s |
| PMM trajectory (`PMMPlanner.trajectory`), all poses known | 7.86 s |

On the same path, the MPPI is slower mainly on the straights (about 4.5 m/s where PMM plans 5–6.5)
and brakes earlier. But a quadrotor cannot fly the PMM plan: it needs full thrust 97% of the time,
a tilt beyond the 1 rad command limit 13% of the time (thrust pointing downward 11%), and switches
the thrust direction instantly 62 times (median 76°). Fed the required angles, the drone's own
attitude model is off by 31° on average. So most of the 1.9 s gap comes from the point-mass
assumption, not from the MPPI flying too cautiously; how much remains would need a bound that
respects the attitude dynamics.

![PMM feasibility](figures/pmm_feasibility.png)

![PMM rollouts with actual dynamics](figures/pmm_rollouts.png)

![PMM vs flown](figures/pmm_vs_flown.png)

## Additional insights

**Where the flown lap loses time.** The drone drops to 0.8–1.4 m/s at the sharp turns, most at the
reversals through the stacked gates 1 & 2 (passes 2/3, 6/7, 10/11). Two poles are passed with
little margin (0.108 m and 0.118 m, contact at 0.101 m), because the spline path itself keeps only
~0.13 m from them.

![Speed profile](figures/speed_profile.png)

## Outlook

The three answers point to the waypoints as the next task:

1. **Geometry:** with the same gates, PMM's curve is only 0.17 s per lap faster than the spline's.
   The type of curve through the waypoints matters little.
2. **Replacing the spline planner:** which waypoints the curve is drawn through matters a lot. The
   spline's repaired points cost PMM up to 2 s, and a path that misses an unrevealed pole too
   narrowly crashes. Where the waypoints are, and on which side of an obstacle, decides more than
   the curve does.
3. **Velocity profile:** PMM's 1.9 s lead is not flyable, so there is nothing to gain from its
   timing; the MPPI's own speed choice is the right one.

What remains is the reference's geometry: the waypoints, and with them the sides obstacles are
passed on and the clearance kept. The additional insights point the same way: the flown lap loses
its time in sharp turns, and the spline passes two poles with only ~0.13 m. Once all poses are
known, the track is static and a better reference can be computed once: a set of waypoints that
gives a collision-free reference and passes every obstacle on the better side.

- **Optimize the spline's waypoints, not PMM's.** Waypoints are not model-independent: the spline's
  repaired points slow PMM down by up to 2 s, and waypoints meant to make the spline cross gates
  straight made PMM loop at gate 3. They have to be optimized for the curve that is flown. For PMM
  that is impractical: every evaluation is itself an optimization (50–350 ms for the whole race),
  its time jumps with small waypoint changes, and collisions are only known after sampling and
  repairing the result. And its velocity profile yields no big benefit (question 3).
- **Choose sides in the planner, not by MPPI noise.** Passing a pole left or right, or which way to
  turn behind a gate, is a discrete choice; the MPPI optimizes locally around its reference and
  rarely switches sides. Enumerate the few relevant combinations, optimize each, keep the best.
- **Objective: what makes the MPPI fast.** The MPPI follows the path's geometry and picks its own
  speed, so a smooth path with continuous curvature and gentle turns; e.g. the path's time under
  lateral and longitudinal acceleration limits (curvature-limited speed profile).
- **Constraints:** clearance to frames and poles plus a margin for tracking error (0.12 m mean,
  0.3 m max deviation), crossing inside each gate's opening, the real track's safety limits.
- **Then compare again:** the optimized spline against today's spline, and PMM through the same
  waypoints, on at least 10 seeds (the differences so far are within the seeds' spread of
  ±0.15 s).
