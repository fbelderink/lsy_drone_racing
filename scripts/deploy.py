"""Launch script for the real race.

Usage:

python deploy.py <path/to/controller.py> <path/to/config.toml>

"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING

import fire
import gymnasium
import numpy as np
import rclpy

from lsy_drone_racing.envs.race_core import RaceCoreEnv
from lsy_drone_racing.utils import load_config, load_controller
from lsy_drone_racing.utils.deploy_viewer import DeployViewer
from lsy_drone_racing.utils.flight_log import end_reason, new_flight_log

if TYPE_CHECKING:
    from lsy_drone_racing.envs.real_race_env import RealDroneRaceEnv

logger = logging.getLogger(__name__)


def main(
    config: str = "level2.toml",
    controller: str | None = None,
    render: bool = False,
    log: bool = False,
    log_dir: str = "logs/flights",
    telemetry_ms: int = 10,
    battery_mah: int | None = None,
    note: str = "",
):
    """Deployment script to run the controller on the real drone.

    Args:
        config: Path to the competition configuration. Assumes the file is in `config/`.
        controller: The name of the controller file in `lsy_drone_racing/control/` or None. If None,
         the controller specified in the config file is used.
        render: Show a live MuJoCo window that mirrors the real race from mocap data.
        log: Record the flight as a flight log, see `lsy_drone_racing.utils.flight_log`. The log is
            saved after the environment is closed, also when the flight ends with an error.
        log_dir: Directory of the flight logs, relative to the repository root.
        telemetry_ms: Sampling period in ms of the onboard telemetry recorded with `log`, see
            `TELEMETRY_BLOCKS` in `lsy_drone_racing.utils.crazyflie`. 0 disables it.
        battery_mah: Capacity of the fitted battery in mAh, stored in the flight log. The drone
            cannot report it, and it changes the drone's mass.
        note: Free text stored in the flight log, e.g. the state of the propellers.
    """
    # Fails here on a typo, before the drone takes off
    battery_mah = None if battery_mah is None else int(battery_mah)
    config_name = config
    rclpy.init()
    config = load_config(Path(__file__).parents[1] / "config" / config)
    if controller is not None:
        config.controller.file = controller

    env: RealDroneRaceEnv = gymnasium.make(
        "RealDroneRacing-v0",
        drones=config.deploy.drones,
        freq=config.env.freq,
        track=config.env.track,
        randomizations=config.env.randomizations,
        dynamics=config.sim.dynamics,
        sensor_range=config.env.sensor_range,
        control_mode=config.env.control_mode,
    )
    viewer = None
    flight_log = None
    next_obs = None
    reason = "ros_shutdown"  # the loop also ends when ROS shuts down
    try:
        if render:
            viewer_sim_config = config.sim.copy_and_resolve_references()
            viewer_sim_config.drone = config.deploy.drones[0]["drone"]
            viewer_sim_config.camera = -1
            viewer_env = RaceCoreEnv(
                n_envs=1,
                n_drones=1,
                freq=config.env.freq,
                sim_config=viewer_sim_config,
                sensor_range=config.env.sensor_range,
                track=config.env.track,
                control_mode=config.env.control_mode,
                seed=config.env.seed,
                device="cpu",
            )
            viewer = DeployViewer(viewer_env)
            viewer.warm_up()

        obs, info = env.reset(seed=config.env.seed, options=config.deploy)
        next_obs = obs  # Set next_obs to avoid errors when the loop never enters
        if log and telemetry_ms > 0:
            try:  # Telemetry is for the log only, the flight goes on without it
                env.unwrapped.drone.start_telemetry(telemetry_ms)
            except Exception as e:
                logger.warning(f"Onboard telemetry could not be started: {e}")

        if render:
            viewer.set_track(
                gates_pos=env.unwrapped.gates.pos,
                gates_quat=env.unwrapped.gates.quat,
                obstacles_pos=env.unwrapped.obstacles.pos,
            )
            viewer.update(obs["pos"], obs["quat"])

        control_path = Path(__file__).parents[1] / "lsy_drone_racing/control"
        controller_path = control_path / config.controller.file
        controller_cls = load_controller(controller_path)
        controller = controller_cls(obs, info, config)
        if log:
            drone = config.deploy.drones[0]
            flight_log = new_flight_log(
                config, config_name, controller, "real", f"cf{drone['id']}", str(drone["drone"])
            )
            if env.unwrapped.battery is not None:
                flight_log.meta.battery_vbat, flight_log.meta.battery_level = env.unwrapped.battery
            flight_log.meta.battery_mah, flight_log.meta.note = battery_mah, str(note)
        start_time = time.perf_counter()
        while rclpy.ok():
            t_loop = time.perf_counter()
            if flight_log is not None:
                t_wall, est_before = time.time(), _estimate_time(env)
            obs, info = env.unwrapped.obs(), env.unwrapped.info()
            obs = {k: v[0] for k, v in obs.items()}
            if flight_log is not None:
                est_after = _estimate_time(env)
            t_control = time.perf_counter()
            action = controller.compute_control(obs, info)
            if flight_log is not None:
                compute_ms = 1e3 * (time.perf_counter() - t_control)
                # When the state was read and when it was estimated, see `_estimate_time`
                flight_log.event("timing", np.array([t_wall, est_before, est_after]))
                flight_log.append(controller.log_step(t_loop, obs, action, compute_ms))
            next_obs, reward, terminated, truncated, info = env.step(action)
            if render:
                viewer.update(next_obs["pos"], next_obs["quat"])
            controller_finished = controller.step_callback(
                action, next_obs, reward, terminated, truncated, info
            )
            if terminated or truncated or controller_finished:
                finished = next_obs["n_gates_passed"] == next_obs["gate_sequence"].shape[0]
                reason = end_reason(finished, terminated, truncated, controller_finished)
                break
            if (dt := (time.perf_counter() - t_loop)) < (1 / config.env.freq):
                time.sleep(1 / config.env.freq - dt)
            else:
                exc = dt - 1 / config.env.freq
                logger.warning(f"Controller execution time exceeded loop frequency by {exc:.3f}s.")
        ep_time = time.perf_counter() - start_time
        finished_track = next_obs["n_gates_passed"] == next_obs["gate_sequence"].shape[0]
        logger.info(f"Track time: {ep_time:.3f}s" if finished_track else "Task not completed")
    except KeyboardInterrupt:
        reason = "interrupted"
        raise
    except Exception as e:
        reason = f"error: {type(e).__name__}: {e}"
        raise
    finally:
        try:
            env.close()
            if viewer is not None:
                viewer.close()
        finally:
            # After closing, so the drone never waits for the file. The log is in memory until here
            if flight_log is not None:
                # Recorded until env.close stopped it, see Crazyflie.telemetry
                for name, fields in env.unwrapped.drone.telemetry().items():
                    flight_log.stream(f"telemetry_{name}", fields)
                log_root = Path(__file__).parents[1] / log_dir
                path = flight_log.save(log_root, end_reason=reason, final_obs=next_obs)
                logger.info(f"Flight log saved to {path}")


def _estimate_time(env: RealDroneRaceEnv) -> float:
    """Wall time (`time.time`) at which the drone's latest state estimate arrived.

    Recorded every step as event `timing`, (3,): the wall time at the start of the step (the same
    instant as the step's `t`, which is `time.perf_counter` time), and this time read right before
    and right after the observation. Both are equal unless a new estimate arrived while the
    observation was read, in which case its fields may come from two different estimates. The age
    of the state at the start of the step is `timing[0] - timing[2]`.
    """
    env = env.unwrapped
    return float(env._ros_connector.est_time[env.drone_name])


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    logging.getLogger("jax").setLevel(logging.ERROR)
    logger.setLevel(logging.INFO)
    logging.getLogger("lsy_drone_racing").setLevel(logging.INFO)
    fire.Fire(main)
