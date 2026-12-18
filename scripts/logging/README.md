# Flight logs

Every simulated and real flight can be recorded to a log file. The logs are shared through W&B,
and can be explored with an interactive viewer.

1. [Record](#recording-a-flight) a flight with `--log`, in the sim or in the lab.
2. [Upload](#uploading-to-wandb) the logs to W&B with `upload_logs.py`.
3. [Fetch](#fetching-from-wandb) logs from W&B on any machine with `fetch_logs.py`.
4. [Look at](#looking-at-a-flight) a flight with `view_log.py` (interactive) or `show_log.py`
   (quick plots).
5. [Check](#checking-l1-flights) flights of the L1 controllers with `analyze_l1.py`.

All commands run from the repository root, in the pixi environment (`pixi shell` for the sim,
`pixi shell -e deploy` in the lab). Both environments include `wandb` and `rerun-sdk`.

## Recording a flight

Recording is off by default. Add `--log` to the usual command:

```bash
# Simulation: one log per episode
python scripts/sim.py --config level2.toml --log
python scripts/sim.py --config real_track.toml --n_runs 10 --render False --log

# Lab
python scripts/deploy.py --config real_track.toml --log
python scripts/deploy.py --config real_track.toml --log --battery_mah 500 --note "new props"
```

In the lab, pass the capacity of the fitted battery with `--battery_mah`: the drone cannot report
it, and it changes the drone's mass. `--note` stores any other remark with the flight.

The logs are written to `logs/flights/<date>/<flight_id>.npz`. Use `--log_dir <dir>` for another
directory, e.g. to keep a test series apart. `logs/` is gitignored.

The flight id is `<drone>_<date>_<time>`: `cf3_20261204_173050` for a real flight with drone `cf3`,
`sim_20261204_173050_r0` for episode 0 of a simulation.

### What is recorded

Every control step stores:

- the observation the action was computed from: position, orientation, velocity, angular velocity
- the action sent to the drone
- the race state: gates passed, gate and obstacle positions as observed (nominal until in sensor
  range), which ones were visited
- the compute time of `compute_control`
- the time: simulated time in the sim, wall time in the lab

The MPPI controller adds its internals: thrust and disturbance estimates, progress along the path,
ESS, temperature, and the planned path of every step. It also records the reference path whenever
the planner changes it.

The L1 controllers (`attitude_l1_mppi*.py`) add the L1 augmentation's internals: MPPI's own
command, the L1 compensation as applied and before its limits, the estimated thrust and
roll/pitch/yaw offsets, the estimated sideways force, and the observer state (see
`L1MPPIStepRecord` in `lsy_drone_racing/utils/flight_log.py`).

In the lab, every step also stores when the state was estimated, as event `timing`:
`[wall time at the start of the step, estimate arrival time before reading the state, the same after]`,
all `time.time()`. `t` is `time.perf_counter()` time, so `timing[:, 0]` aligns the two clocks,
and `timing[:, 0] - timing[:, 2]` is the age of the state when the step started. If the two
arrival times differ, a new estimate arrived while the state was read. See `_estimate_time` in
`scripts/deploy.py`.

In the lab, the log also stores the drone's onboard telemetry as streams, every 10 ms by default
(`--telemetry_ms`, 0 disables it), see `TELEMETRY_BLOCKS` in `lsy_drone_racing/utils/crazyflie.py`:

- `telemetry_thrust`: the thrust setpoint as the firmware received it (`ctrltarget.thrust`, PWM
  units), the collective thrust its controller commands (`controller.cmd_thrust`), the specific force
  along the body z axis from the IMU (`acc.z` in g, the thrust received is about
  `mass * 9.81 * acc.z`), the battery voltage under load (`pm.vbat`), and the four motor commands
  after the firmware's cap and battery compensation (`motor.m1`-`m4`, 0 to 65535)
- `telemetry_motors`: the motor commands before the cap (`motor.m1req`-`m4req`, above 65535 means
  saturated) and the motor speeds the ESCs report (`motor.m1_rpm`-`m4_rpm`)
- `telemetry_attitude`: the attitude setpoint as received (`ctrltarget.roll`/`pitch`) and the onboard
  attitude estimate (`stateEstimate.roll`/`pitch`/`yaw`), in deg, in the firmware's convention

Every sample has `t`, the arrival time in the clock of the steps' `t`, and `fw_time_ms`, the
firmware's timestamp. The firmware samples exactly every period; the arrival adds the radio's
latency and jitter, so align the two clocks on the earliest arrivals. A variable the firmware does
not know is skipped with a warning. The telemetry ends when the environment closes, before the
drone returns to its start. Read a stream with `load_flight(path).streams["telemetry_thrust"]`.

Once per flight, the log also stores:

- **Metadata:** controller, configs, git commit (and whether there were uncommitted changes),
  drone, start time, duration, gates passed, and why the flight ended. In the lab also the
  battery voltage and charge, read before arming, and the battery capacity and note if given.
- **End reason:** `finished`, `terminated` (crash or out of bounds), `timeout`,
  `controller_finished`, and in the lab also `interrupted` (Ctrl-C) or `error: <message>`.
- **Final state:** the state after the last action, stored separately.

### In the lab

The log is saved after the flight ends and the environment is closed, including when the flight
is stopped with Ctrl-C or ends with an error. Each saved log is printed at the end of the run.

### In the simulation

The sim moves a crashed or finished drone out of the arena. The final state is then not stored,
because it is not where the drone flew to.

To record another controller, implement `log_step` (and optionally `log_config`) in it, see
`lsy_drone_racing/control/controller.py`. Without them, the base fields above are recorded.

## Uploading to W&B

All flights go to one W&B project, set in `config/data/wandb.toml`. Every flight becomes one run,
with the flight id as run name:

- **config:** the metadata of the flight
- **summary:** outcome and a few statistics (max speed, compute time, ...)
- **tags:** source (`sim`/`real`), drone, config, battery capacity (if given) and end reason,
  e.g. `real`, `cf3`, `real_track`, `500mAh`, `terminated`
- **charts:** speed, height, compute time and the MPPI internals over the flight
- **files:** the `.npz` log itself

The runs table is the index of all flights: filter, sort and group by these fields.

### Access

- **Lab PC:** uploads with the team's service account. Its API key is in
  `secrets/wandb_api_key`, readable only by the lab user. `secrets/` is gitignored; never commit
  the key or share it.
- **Your own machine:** log in once with your own account, which needs to be in the W&B team:

  ```bash
  wandb login
  ```

### Upload

```bash
python scripts/logging/upload_logs.py                      # all local logs not uploaded yet
python scripts/logging/upload_logs.py --source real        # only real flights
python scripts/logging/upload_logs.py <log.npz> <log.npz>  # only these files
WANDB_MODE=offline python scripts/logging/upload_logs.py   # dry run, nothing is sent
```

Logs that are already in the project are skipped, so the script can be run after every lab
session without creating duplicates. A failed upload is reported, and retried by the next run.

## Fetching from W&B

Download logs into `logs/flights/<date>/`. Logs that already exist locally are skipped.

```bash
python scripts/logging/fetch_logs.py                               # every flight
python scripts/logging/fetch_logs.py --source real --drone cf3     # real flights with cf3
python scripts/logging/fetch_logs.py --config real_track.toml
python scripts/logging/fetch_logs.py --since 2026-12-01 --finished False
python scripts/logging/fetch_logs.py --tag terminated --tag real   # flights with all these tags
python scripts/logging/fetch_logs.py --overwrite                   # download again
```

All filters combine. For anything else, filter in the W&B runs table.

## Looking at a flight

### Interactive viewer

`view_log.py` opens flights in the [Rerun](https://rerun.io) viewer:

```bash
python scripts/logging/view_log.py                          # latest log in logs/flights
python scripts/logging/view_log.py <log.npz>
python scripts/logging/view_log.py <log.npz> <log.npz>      # compare flights, times start at 0
python scripts/logging/view_log.py <log.npz> --save out.rrd # save instead, open with `rerun out.rrd`
```

All views share one timeline. Scrub or play it to see the flight step by step.

Logs of the L1 controllers get four more plots: the L1 thrust (MPPI's command, the compensation as
applied and before its limits, the estimated offset and, for lab flights, the offset measured by
the IMU, see below), the angle compensation, the angle offset estimates and the sideways force.

## Checking L1 flights

`analyze_l1.py` prints what a lab test of the L1 controllers needs to know about each flight:

```bash
python scripts/logging/analyze_l1.py                                # latest log in logs/flights
python scripts/logging/analyze_l1.py logs/flights/2026-12-19/*.npz  # one report per flight + table
python scripts/logging/analyze_l1.py <log.npz> ... --out l1.jsonl   # also as JSON lines
```

- **Thrust estimate vs. IMU:** the thrust offset the L1 controller should estimate, from the
  specific force the IMU measured (`acc.z`), compared with its estimate: means, difference and
  correlation. A large difference means the L1 estimate does not describe the drone.
- **Limits:** how often the thrust command sat at the drone's limit, and how often the caps or the
  action limits held the L1 compensation back.
- **Motor saturation:** how often the firmware requested more than a motor can give
  (`motor.m1req`-`m4req` above 65535), per motor and the longest stretch.
- **Delay:** the age of the state, the compute time, and the delay until the drone received the
  command (`ctrltarget.thrust` compared with the sent thrust). Their sum is the suggested value for
  the controllers' `delay_s`.

Statistics cover the airborne part of the flight (5 cm above the start, where the L1 controller
runs). Logs of other controllers, e.g. `attitude_mppi.py`, get the checks that need no L1
internals, as a comparison. Uploaded runs carry the same numbers in their W&B summary and the L1
internals in their charts. The checks are in `lsy_drone_racing/utils/l1_analysis.py`.

### In your own code

```python
from lsy_drone_racing.utils.flight_log import load_flight

flight = load_flight("logs/flights/2026-12-04/cf3_20261204_173050.npz")
flight.meta["end_reason"]  # metadata as a dict
flight.steps["pos"]  # (T, 3), one array per recorded field
flight.events["reference_path"]  # [(step, data), ...]
```

The file format is described in `lsy_drone_racing/utils/flight_log.py`.
