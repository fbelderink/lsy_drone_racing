"""Simulate the competition as in the IROS 2022 Safe Robot Learning competition.

Run as:

    $ python scripts/sim.py --config level0.toml

Look for instructions in `README.md` and in the official documentation.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING

import fire
import gymnasium
from gymnasium.wrappers.jax_to_numpy import JaxToNumpy

from lsy_drone_racing.utils import load_config, load_controller
from lsy_drone_racing.utils.flight_log import end_reason, new_flight_log

if TYPE_CHECKING:
    from lsy_drone_racing.control.controller import Controller
    from lsy_drone_racing.envs.drone_race import DroneRaceEnv


logger = logging.getLogger(__name__)


def simulate(
    config: str = "level0.toml",
    controller: str | None = None,
    n_runs: int = 1,
    render: bool | None = None,
    log: bool = False,
    log_dir: str = "logs/flights",
) -> list[float]:
    """Evaluate the drone controller over multiple episodes.

    Args:
        config: The path to the configuration file. Assumes the file is in `config/`.
        controller: The name of the controller file in `lsy_drone_racing/control/` or None. If None,
            the controller specified in the config file is used.
        n_runs: The number of episodes.
        render: Enable/disable rendering the simulation.
        log: Record every episode as a flight log, see `lsy_drone_racing.utils.flight_log`.
        log_dir: Directory of the flight logs, relative to the repository root.

    Returns:
        A list of episode times.
    """
    config_name = config
    # Load configuration and check if firmare should be used.
    config = load_config(Path(__file__).parents[1] / "config" / config)
    if controller is not None:
        config.controller.file = controller
    log_root = Path(__file__).parents[1] / log_dir
    if render is None:
        render = config.sim.render
    else:
        config.sim.render = render
    # Load the controller module
    control_path = Path(__file__).parents[1] / "lsy_drone_racing/control"
    controller_path = control_path / (controller or config.controller.file)
    controller_cls = load_controller(controller_path)  # This returns a class, not an instance
    # Create the racing environment
    env: DroneRaceEnv = gymnasium.make(
        config.env.id,
        freq=config.env.freq,
        sim_config=config.sim,
        sensor_range=config.env.sensor_range,
        control_mode=config.env.control_mode,
        track=config.env.track,
        disturbances=config.env.get("disturbances"),
        randomizations=config.env.get("randomizations"),
        seed=config.env.seed,
    )
    env = JaxToNumpy(env)

    ep_times = []
    for run in range(n_runs):  # Run n_runs episodes with the controller
        obs, info = env.reset()
        controller: Controller = controller_cls(obs, info, config)
        flight_log = None
        if log:
            drone = str(config.sim.drone)
            flight_log = new_flight_log(config, config_name, controller, "sim", "sim", drone, run)
        i = 0
        fps = 60

        while True:
            curr_time = i / config.env.freq

            t_loop = time.perf_counter()
            action = controller.compute_control(obs, info)
            control_time = time.perf_counter() - t_loop
            if flight_log is not None:
                # Simulated time: the simulation does not run in real time
                flight_log.append(controller.log_step(curr_time, obs, action, 1e3 * control_time))

            obs, reward, terminated, truncated, info = env.step(action)
            # Update the controller internal state and models.
            t_callback = time.perf_counter()
            controller_finished = controller.step_callback(
                action, obs, reward, terminated, truncated, info
            )
            if (exc := time.perf_counter() - t_callback + control_time - 1 / config.env.freq) > 0:
                logger.warning(f"Controller execution time exceeded loop frequency by {exc:.3f}s.")
            # Add up reward, collisions
            if terminated or truncated or controller_finished:
                break
            if config.sim.render:  # Render the sim if selected.
                if ((i * fps) % config.env.freq) < fps:
                    controller.render_callback(env.unwrapped.sim)
                    env.render()
            i += 1

        finished = obs["n_gates_passed"] == obs["gate_sequence"].shape[0]
        if flight_log is not None:
            reason = end_reason(finished, terminated, truncated, controller_finished)
            path = flight_log.save(log_root, end_reason=reason, final_obs=obs)
            logger.info(f"Flight log saved to {path}")
        controller.episode_callback()  # Update the controller internal state and models.
        log_episode_stats(obs, curr_time)
        controller.episode_reset()
        ep_times.append(curr_time if finished else None)

    # Close the environment
    env.close()
    return ep_times


def log_episode_stats(obs: dict, curr_time: float):
    """Log the statistics of a single episode."""
    finished = obs["n_gates_passed"] == obs["gate_sequence"].shape[0]
    logger.info(
        f"Flight time (s): {curr_time}\n"
        f"Finished: {finished}\n"
        f"Gates passed: {obs['n_gates_passed']}\n"
    )


if __name__ == "__main__":
    logging.basicConfig()
    logging.getLogger("lsy_drone_racing").setLevel(logging.INFO)
    logger.setLevel(logging.INFO)
    fire.Fire(simulate, serialize=lambda _: None)
