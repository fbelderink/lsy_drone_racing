"""Vectorized training environment: the race env's pure JAX core with the AC-MPC reward.

`RaceCoreEnv` keeps its state in `EnvData`, and its `_step` and `_reset` are pure jit-compiled
functions of it. `TrainEnv` wraps them into pure functions as well, so a whole rollout can run in
one `jax.lax.scan` on the GPU. Episodes end on a crash, a gate miss, the finish or the step limit,
and the ended worlds are reset in the same step.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, NamedTuple

import jax
import jax.numpy as jnp

from lsy_drone_racing.control.ac_mpc.observation import (
    gate_pose,
    mpc_state,
    policy_observation,
    target_gates,
)
from lsy_drone_racing.control.ac_mpc.reward import MISS_RADIUS, Events, plane_crossing, step_reward
from lsy_drone_racing.envs.race_core import RaceCoreEnv, obs

if TYPE_CHECKING:
    from jax import Array
    from ml_collections import ConfigDict

    from lsy_drone_racing.envs.race_core import EnvData

MAX_EPISODE_STEPS = 1500  # The env's limit (30 s at 50 Hz)


class StepInfo(NamedTuple):
    """Per-world outcome of one step, each with shape (n_envs,)."""

    done: Array
    finished: Array
    crashed: Array
    missed: Array
    truncated: Array
    gates_passed: Array  # Gates passed in the episode so far (before a reset)
    steps: Array  # Steps of the episode so far (before a reset)


def drone_obs(data: EnvData) -> dict[str, Array]:
    """The env observation of the single drone of every world (drone axis removed).

    Args:
        data: The env data.

    Returns:
        The observation dict with a leading world axis.
    """
    return jax.tree.map(lambda v: v[:, 0], obs(data))


def true_gates_obs(data: EnvData) -> dict[str, Array]:
    """Like `drone_obs`, but with the true gate poses instead of the sensed ones.

    Args:
        data: The env data.

    Returns:
        The observation dict with a leading world axis.
    """
    return drone_obs(data) | {"gates_pos": data.gates_pos, "gates_quat": data.gates_quat}


class TrainEnv:
    """The race env as pure functions for PPO, with `n_envs` worlds of one drone each."""

    def __init__(
        self, config: ConfigDict, n_envs: int, seed: int, device: Literal["cpu", "gpu"] = "gpu"
    ):
        """Build the core env from a race config.

        Args:
            config: Race config (e.g. `real_track.toml`), with control mode "attitude".
            n_envs: Number of parallel worlds.
            seed: Seed of the env's randomization.
            device: Device of the env and the simulation.
        """
        if config.env.control_mode != "attitude":
            raise ValueError("AC-MPC needs the attitude control mode")
        self.core = RaceCoreEnv(
            n_envs=n_envs,
            n_drones=1,
            freq=config.env.freq,
            sim_config=config.sim,
            sensor_range=config.env.sensor_range,
            track=config.env.track,
            control_mode=config.env.control_mode,
            disturbances=config.env.get("disturbances"),
            randomizations=config.env.get("randomizations"),
            seed=seed,
            max_episode_steps=MAX_EPISODE_STEPS,
            device=device,
        )
        self.n_envs = n_envs
        self.n_gates = int(self.core.data.gate_sequence.shape[0])
        self._seed = seed

    def reset(self) -> EnvData:
        """Reset all worlds.

        Returns:
            The env data.
        """
        data, _ = self.core._reset(self.core.data, self._seed)
        return data

    @staticmethod
    def observe(data: EnvData) -> tuple[Array, Array]:
        """Policy observations and MPC states of all worlds.

        Args:
            data: The env data.

        Returns:
            Observations with shape (n_envs, N_OBS) and MPC states with shape (n_envs, 12).
        """
        drone = drone_obs(data)
        return jax.vmap(policy_observation)(drone), jax.vmap(mpc_state)(drone)

    def step(self, data: EnvData, action: Array) -> tuple[EnvData, Array, StepInfo]:
        """Step all worlds, compute the rewards and reset the worlds whose episode ended.

        Args:
            data: The env data.
            action: Actions [roll, pitch, yaw, thrust] with shape (n_envs, 4).

        Returns:
            The new env data, the rewards with shape (n_envs,), and the step outcome.
        """
        before = true_gates_obs(data)
        target_index, _ = jax.vmap(target_gates)(before)
        target_pos, target_rot = jax.vmap(gate_pose)(before, target_index)
        prev_pos = before["pos"]
        n_before = before["n_gates_passed"]

        data, (_, _, terminated, _, _) = self.core._step(data, action[:, None, :])

        after = drone_obs(data)
        n_after = after["n_gates_passed"]
        finished = n_after >= self.n_gates
        passed = n_after > n_before
        crashed = terminated[:, 0] & ~finished
        crossed, radius = jax.vmap(plane_crossing)(prev_pos, after["pos"], target_pos, target_rot)
        missed = crossed & (radius < MISS_RADIUS) & ~passed & ~crashed
        events = Events(passed=passed, finished=finished, crashed=crashed, missed=missed)
        reward = jax.vmap(step_reward)(prev_pos, after["pos"], target_pos, after["ang_vel"], events)
        truncated = data.steps >= MAX_EPISODE_STEPS
        done = crashed | finished | missed | truncated
        info = StepInfo(
            done=done,
            finished=finished,
            crashed=crashed,
            missed=missed,
            truncated=truncated & ~(crashed | finished | missed),
            gates_passed=n_after,
            steps=data.steps,
        )
        data = jax.lax.cond(
            done.any(), lambda d: self.core._reset(d, None, done)[0], lambda d: d, data
        )
        return data, reward.astype(jnp.float32), info
