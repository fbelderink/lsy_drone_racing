"""One seeded simulation episode with controller parameter overrides, as in `scripts/sim.py`.

Unlike `scripts/sim.py`, the episode also ends when the drone leaves the track's safety limits
(`env.track.safety_limits`), as it does on the real track (`envs/real_race_env.py`). The simulator
itself only stops the drone at its own, wider position limits.
"""

from __future__ import annotations

from pathlib import Path

import gymnasium
import jax
import numpy as np
from gymnasium.wrappers.jax_to_numpy import JaxToNumpy

from lsy_drone_racing.tuning.reward import EpisodeResult
from lsy_drone_racing.utils import load_config, load_controller

REPO = Path(__file__).parents[2]


def outside_limits(
    pos: np.ndarray, pos_limit_low: list[float], pos_limit_high: list[float]
) -> bool:
    """Check whether the drone is outside the safety limits.

    The floor (the lower z-limit) is not checked: the drone starts on it, slightly below the limit
    in the simulator, and the simulator already ends the episode on floor contact after takeoff.

    Args:
        pos: Drone position with shape (3,). A disabled drone's position is [-1, -1, -1], which
            does not count as outside: it ended the episode already.
        pos_limit_low: Lower position limits with shape (3,).
        pos_limit_high: Upper position limits with shape (3,).

    Returns:
        True if the drone is outside the limits.
    """
    pos = np.asarray(pos)
    if np.all(pos == -1):
        return False
    below = np.any(pos[:2] < np.asarray(pos_limit_low)[:2])
    return bool(below or np.any(pos > np.asarray(pos_limit_high)))


def run_episode(
    config_name: str, controller_name: str, seed: int, overrides: dict
) -> EpisodeResult:
    """Run one episode without rendering.

    The seed and the overrides are set in the loaded config in memory; the config file is not
    changed. The episode's result depends only on the seed and the overrides. Leaving the safety
    limits counts as a failed episode.

    Args:
        config_name: Config file name in `config/`.
        controller_name: Controller file path relative to `lsy_drone_racing/control/`.
        seed: Seed of the environment's randomization.
        overrides: Controller parameters by name, passed as `config.controller.params`.

    Returns:
        The outcome of the episode.
    """
    config = load_config(REPO / "config" / config_name)
    config.sim.render = False
    config.env.seed = seed
    config.controller.params = overrides
    controller_cls = load_controller(REPO / "lsy_drone_racing/control" / controller_name)
    env = JaxToNumpy(
        gymnasium.make(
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
    )
    limits = config.env.track.safety_limits
    obs, info = env.reset()
    controller = controller_cls(obs, info, config)
    step = 0
    left_limits = False
    while True:
        action = controller.compute_control(obs, info)
        obs, reward, terminated, truncated, info = env.step(action)
        done = controller.step_callback(action, obs, reward, terminated, truncated, info)
        left_limits = outside_limits(obs["pos"], limits.pos_limit_low, limits.pos_limit_high)
        if terminated or truncated or done or left_limits:
            break
        step += 1
    env.close()
    # Every episode compiles a new controller and env; without this, a worker process keeps the
    # compiled code of all its past episodes, about 0.6 GB each
    jax.clear_caches()
    n_gates = len(obs["gate_sequence"])
    return EpisodeResult(
        seed=seed,
        finished=bool(obs["n_gates_passed"] == n_gates) and not left_limits,
        gates_passed=int(obs["n_gates_passed"]),
        n_gates=n_gates,
        lap_time=step / config.env.freq,
    )
