"""Vectorized training environment: the race env's pure JAX core with the AC-MPC reward.

`RaceCoreEnv` keeps its state in `EnvData`, and its `_step` and `_reset` are pure jit-compiled
functions of it. `TrainEnv` wraps them into pure functions as well, so a whole rollout can run in
one `jax.lax.scan` on the GPU. Episodes end on a crash, a gate miss, the finish, the step limit or,
for episodes from the track's start, when the drone has not taken off within `TAKEOFF_STEPS`. The
ended worlds are reset in the same step. Leaving the track's safety limits counts as a crash, as in
the evaluation (`tuning/episode.py`) and on the real track; the simulator alone only disables the
drone at its own, wider position limits.

To explore beyond the first gate, a share of the episodes starts mid-track (Song et al., IROS
2021): in the air before a random gate of the sequence, with the gates before it counted as passed.
Lap statistics only count the episodes that start at the track's start.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from crazyflow.dynamics import Dynamics, load_params

from lsy_drone_racing.control.ac_mpc.observation import (
    gate_pose,
    mpc_state,
    policy_observation,
    target_gates,
)
from lsy_drone_racing.control.ac_mpc.reward import (
    MISS_RADIUS,
    Events,
    new_milestones,
    plane_crossing,
    step_reward,
)
from lsy_drone_racing.envs.race_core import RaceCoreEnv, _update_visited_objects, obs

if TYPE_CHECKING:
    from jax import Array
    from ml_collections import ConfigDict

    from lsy_drone_racing.envs.race_core import EnvData

MAX_EPISODE_STEPS = 1500  # The env's limit (30 s at 50 Hz)
TRACK_START_PROB = 0.5  # Default share of the episodes from the track's start, the rest mid-track
START_DISTANCE = (0.5, 1.5)  # Distance of a mid-track start before its gate along the pass (m)
START_OFFSET = 0.1  # Uniform offset of a mid-track start in the gate plane, each axis (m)
START_SPEED = (0.0, 2.0)  # Speed of a mid-track start towards its gate (m/s)
# Mid-track starts stay this far inside the track's safety limits in x and y; starts that would lie
# beyond are moved closer to their gate (m).
START_LIMIT_MARGIN = 0.2
# An episode from the track's start ends as idle (penalized like a crash) if the drone is still
# below this height after this many steps: otherwise staying on the ground is a safe local optimum.
TAKEOFF_STEPS = 50
TAKEOFF_HEIGHT = 0.2  # m


class EnvState(NamedTuple):
    """State of all worlds."""

    data: EnvData
    from_start: Array  # Whether the running episode started at the track's start (n_envs,)
    max_height: Array  # Highest height of the running episode so far (m) (n_envs,)


class StepInfo(NamedTuple):
    """Per-world outcome of one step, each with shape (n_envs,)."""

    done: Array
    finished: Array
    crashed: Array
    missed: Array
    idle: Array
    outside: Array  # Left the safety limits (also counted in `crashed`)
    truncated: Array
    gates_passed: Array  # Gates passed in the episode so far (before a reset)
    steps: Array  # Steps of the episode so far (before a reset)
    from_start: Array  # Whether the episode started at the track's start (before a reset)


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


def start_before_gate(
    key: Array, gate_pos: Array, rot: Array, xy_low: Array, xy_high: Array
) -> tuple[Array, Array]:
    """Random position and velocity of a start before a gate, flying towards it.

    The distance to the gate is shortened where needed to keep the start within the given x and y
    bounds (the gate itself must lie within them).

    Args:
        key: Random key.
        gate_pos: Gate center with shape (3,).
        rot: Rotation of the gate's passing frame with shape (3, 3).
        xy_low: Lower bounds of the start's x and y with shape (2,).
        xy_high: Upper bounds of the start's x and y with shape (2,).

    Returns:
        Position and velocity in the world frame, each with shape (3,).
    """
    key_distance, key_offset, key_speed = jax.random.split(key, 3)
    distance = jax.random.uniform(key_distance, minval=START_DISTANCE[0], maxval=START_DISTANCE[1])
    offset = jax.random.uniform(key_offset, (2,), minval=-START_OFFSET, maxval=START_OFFSET)
    speed = jax.random.uniform(key_speed, minval=START_SPEED[0], maxval=START_SPEED[1])
    # Largest distance along -x of the passing frame that stays within the xy limits
    away = -rot[:2, 0]
    room = jnp.where(away > 0, xy_high - gate_pos[:2], xy_low - gate_pos[:2])
    safe = jnp.where(jnp.abs(away) > 1e-6, room / jnp.where(away == 0, 1.0, away), jnp.inf)
    distance = jnp.minimum(distance, jnp.min(safe))
    pos = gate_pos + rot @ jnp.concatenate((-distance[None], offset))
    return pos, speed * rot[:, 0]


def outside_limits(pos: Array, low: Array, high: Array) -> Array:
    """Whether a drone is outside the safety limits, as `tuning.episode.outside_limits` checks it.

    The floor (the lower z-limit) is not checked: the drone starts on it, and the simulator already
    disables the drone on floor contact.

    Args:
        pos: Drone position with shape (3,).
        low: Lower position limits with shape (3,).
        high: Upper position limits with shape (3,).

    Returns:
        Whether the drone is outside, a boolean scalar.
    """
    return jnp.any(pos[:2] < low[:2]) | jnp.any(pos > high)


def hover_rotor_speed(drone: str) -> float:
    """Rotor speed (RPM) of the first-principles model at which the four rotors carry the weight.

    Args:
        drone: Drone name.

    Returns:
        The rotor speed in RPM.
    """
    p = load_params(Dynamics.first_principles, drone)
    k0, k1, k2 = np.asarray(p["rpm2thrust"], dtype=float)
    force = float(p["mass"]) * float(-np.asarray(p["gravity_vec"])[-1]) / 4
    return float((-k1 + np.sqrt(k1**2 - 4 * k2 * (k0 - force))) / (2 * k2))


class TrainEnv:
    """The race env as pure functions for PPO, with `n_envs` worlds of one drone each."""

    def __init__(
        self,
        config: ConfigDict,
        n_envs: int,
        seed: int,
        device: Literal["cpu", "gpu"] = "gpu",
        track_start_prob: float = TRACK_START_PROB,
    ):
        """Build the core env from a race config.

        Args:
            config: Race config (e.g. `real_track.toml`), with control mode "attitude".
            n_envs: Number of parallel worlds.
            seed: Seed of the env's randomization.
            device: Device of the env and the simulation.
            track_start_prob: Share of the episodes that start at the track's start (1 for
                evaluation), the others start mid-track.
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
        self.dt = 1.0 / config.env.freq
        self.track_start_prob = track_start_prob
        self.n_gates = int(self.core.data.gate_sequence.shape[0])
        self._seed = seed
        limits = config.env.track.safety_limits
        self._limit_low = jnp.asarray(limits.pos_limit_low, dtype=jnp.float32)
        self._limit_high = jnp.asarray(limits.pos_limit_high, dtype=jnp.float32)
        # Mid-air starts get hover rotor speeds; the other dynamics models have no rotor state
        self._start_rotor_speed = (
            hover_rotor_speed(config.sim.drone)
            if config.sim.dynamics == "first_principles"
            else None
        )

    def reset(self) -> EnvState:
        """Reset all worlds.

        Returns:
            The state of all worlds.
        """
        data, _ = self.core._reset(self.core.data, self._seed)
        return self._start_mid_track(data, jnp.ones(self.n_envs, dtype=bool))

    def _reset_worlds(self, data: EnvData, mask: Array) -> EnvState:
        """Reset the masked worlds, a share of them to mid-track starts.

        Args:
            data: The env data.
            mask: Worlds to reset with shape (n_envs,).

        Returns:
            The state of all worlds; `from_start` is only meaningful for the reset worlds.
        """
        data, _ = self.core._reset(data, None, mask)
        return self._start_mid_track(data, mask)

    def _start_mid_track(self, data: EnvData, mask: Array) -> EnvState:
        """Move a random share of the masked, freshly reset worlds to a start before a random gate.

        Args:
            data: The env data, with the masked worlds just reset.
            mask: Freshly reset worlds with shape (n_envs,).

        Returns:
            The state of all worlds.
        """
        n = self.n_envs
        key, key_share, key_gate, key_start = jax.random.split(data.sim_data.core.rng_key, 4)
        mid_track = mask & (jax.random.uniform(key_share, (n,)) >= self.track_start_prob)
        seq_index = jax.random.randint(key_gate, (n,), 1, self.n_gates)
        gate_pos, rot = jax.vmap(gate_pose)(true_gates_obs(data), seq_index)
        pos, vel = jax.vmap(start_before_gate, in_axes=(0, 0, 0, None, None))(
            jax.random.split(key_start, n),
            gate_pos,
            rot,
            self._limit_low[:2] + START_LIMIT_MARGIN,
            self._limit_high[:2] - START_LIMIT_MARGIN,
        )

        def put(old: Array, new: Array) -> Array:
            return jnp.where(mid_track[:, None, None], new[:, None, :], old)

        states = data.sim_data.states
        rotor_vel = states.rotor_vel
        if self._start_rotor_speed is not None:
            rotor_vel = put(rotor_vel, jnp.full((n, 4), self._start_rotor_speed))
        states = states.replace(
            pos=put(states.pos, pos),
            vel=put(states.vel, vel),
            quat=put(states.quat, jnp.tile(jnp.array([0.0, 0.0, 0.0, 1.0]), (n, 1))),
            ang_vel=put(states.ang_vel, jnp.zeros((n, 3))),
            rotor_vel=rotor_vel,
        )
        core = data.sim_data.core.replace(rng_key=key)
        data = data.replace(
            sim_data=data.sim_data.replace(states=states, core=core),
            n_gates_passed=jnp.where(mid_track[:, None], seq_index[:, None], data.n_gates_passed),
            last_drone_pos=put(data.last_drone_pos, pos),
        )
        return EnvState(
            data=_update_visited_objects(data),
            from_start=~mid_track,
            max_height=data.sim_data.states.pos[:, 0, 2],
        )

    @staticmethod
    def observe(state: EnvState) -> tuple[Array, Array]:
        """Policy observations and MPC states of all worlds.

        Args:
            state: The state of all worlds.

        Returns:
            Observations with shape (n_envs, N_OBS) and MPC states with shape (n_envs, 12).
        """
        drone = drone_obs(state.data)
        return jax.vmap(policy_observation)(drone), jax.vmap(mpc_state)(drone)

    def step(self, state: EnvState, action: Array) -> tuple[EnvState, Array, StepInfo]:
        """Step all worlds, compute the rewards and reset the worlds whose episode ended.

        Args:
            state: The state of all worlds.
            action: Actions [roll, pitch, yaw, thrust] with shape (n_envs, 4).

        Returns:
            The new state, the rewards with shape (n_envs,), and the step outcome.
        """
        data = state.data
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
        outside = jax.vmap(outside_limits, in_axes=(0, None, None))(
            after["pos"], self._limit_low, self._limit_high
        )
        outside = outside & ~terminated[:, 0] & ~finished
        crashed = (terminated[:, 0] & ~finished) | outside
        crossed, radius = jax.vmap(plane_crossing)(prev_pos, after["pos"], target_pos, target_rot)
        missed = crossed & (radius < MISS_RADIUS) & ~passed & ~crashed
        idle = (
            state.from_start
            & (data.steps == TAKEOFF_STEPS)
            & (after["pos"][:, 2] < TAKEOFF_HEIGHT)
            & ~crashed
        )
        events = Events(passed=passed, finished=finished, crashed=crashed, missed=missed, idle=idle)
        height = after["pos"][:, 2]
        climb = jax.vmap(new_milestones)(state.max_height, height)
        max_height = jnp.maximum(state.max_height, height)
        reward = jax.vmap(step_reward)(
            prev_pos, after["pos"], target_pos, after["ang_vel"], climb, events
        )
        truncated = data.steps >= MAX_EPISODE_STEPS
        done = crashed | finished | missed | idle | truncated
        info = StepInfo(
            done=done,
            finished=finished,
            crashed=crashed,
            missed=missed,
            idle=idle,
            outside=outside,
            truncated=truncated & ~(crashed | finished | missed | idle),
            gates_passed=n_after,
            steps=data.steps,
            from_start=state.from_start,
        )
        reset = jax.lax.cond(
            done.any(),
            lambda d: self._reset_worlds(d, done),
            lambda d: EnvState(d, state.from_start, max_height),
            data,
        )
        from_start = jnp.where(done, reset.from_start, state.from_start)
        max_height = jnp.where(done, reset.max_height, max_height)
        new_state = EnvState(reset.data, from_start, max_height)
        return new_state, reward.astype(jnp.float32), info
