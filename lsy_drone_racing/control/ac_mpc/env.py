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

A world flies every drone of the config's track (`track.drones`). An optional opponent
(`opponents.py`) flies some of them; the others are trained, each one agent: the observations,
actions, rewards and step outcomes have one row per agent, world-major (the trained drones of world
0, then those of world 1, ...), so with one drone the rows are the worlds. A drone whose episode
ended is disabled, as `multi_sim.py` disables crashed drones, and its world resets once all its
trained drones are done. Mid-track starts put all drones of a world before the same gate, side by
side.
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
from lsy_drone_racing.envs.race_core import (
    RaceCoreEnv,
    _update_visited_objects,
    _warp_disabled_drones,
    obs,
)

if TYPE_CHECKING:
    from jax import Array
    from ml_collections import ConfigDict

    from lsy_drone_racing.control.ac_mpc.opponents import Opponent
    from lsy_drone_racing.envs.race_core import EnvData

MAX_EPISODE_STEPS = 1500  # The env's limit (30 s at 50 Hz)
TRACK_START_PROB = 0.5  # Default share of the episodes from the track's start, the rest mid-track
START_DISTANCE = (0.5, 1.5)  # Distance of a mid-track start before its gate along the pass (m)
START_OFFSET = 0.1  # Uniform offset of a mid-track start in the gate plane, each axis (m)
START_SPEED = (0.0, 2.0)  # Speed of a mid-track start towards its gate (m/s)
# Lateral distance between neighbouring drones of a mid-track start, as on the start pads (m)
START_SPACING = 0.4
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
    # Per drone (n_envs * n_drones,), world-major, including the opponent's drones:
    max_height: Array  # Highest height of the drone's running episode so far (m)
    racing: Array  # Whether the drone's episode is still running
    new_episode: Array  # Worlds whose episode started with the last step or reset (n_envs,)


class StepInfo(NamedTuple):
    """Per-agent outcome of one step, each (n_agents,); only racing agents have events."""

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


def race_settings(config: ConfigDict) -> tuple[int, float, str]:
    """Env frequency, sensor range and control mode of a single- or multi-drone race config.

    Multi-drone configs give them per drone in `env.kwargs`; the training env needs them equal.

    Args:
        config: Race config.

    Returns:
        The frequency (Hz), the sensor range (m) and the control mode.

    Raises:
        ValueError: If the drones of a multi-drone config have different settings.
    """
    if "kwargs" not in config.env:
        return config.env.freq, config.env.sensor_range, config.env.control_mode
    settings = {(k["freq"], k["sensor_range"], k["control_mode"]) for k in config.env.kwargs}
    if len(settings) > 1:
        raise ValueError(f"Drones need the same freq, sensor range and control mode: {settings}")
    return settings.pop()


def agent_obs(data: EnvData) -> dict[str, Array]:
    """The env observation of every drone of every world, one row per agent.

    Args:
        data: The env data.

    Returns:
        The observation dict with a leading agent axis (world-major).
    """
    return jax.tree.map(lambda v: v.reshape(-1, *v.shape[2:]), obs(data))


def true_gates_obs(data: EnvData) -> dict[str, Array]:
    """Like `drone_obs`, but with the true gate poses instead of the sensed ones.

    Args:
        data: The env data.

    Returns:
        The observation dict with a leading agent axis.
    """
    n_drones = data.n_gates_passed.shape[1]
    true_gates = {
        "gates_pos": jnp.repeat(data.gates_pos, n_drones, axis=0),
        "gates_quat": jnp.repeat(data.gates_quat, n_drones, axis=0),
    }
    return agent_obs(data) | true_gates


def start_before_gate(
    key: Array, gate_pos: Array, rot: Array, xy_low: Array, xy_high: Array, lateral: Array = 0.0
) -> tuple[Array, Array]:
    """Random position and velocity of a start before a gate, flying towards it.

    The distance to the gate is shortened where needed to keep the start within the given x and y
    bounds (the gate itself must lie within them; the lateral shift is not checked).

    Args:
        key: Random key.
        gate_pos: Gate center with shape (3,).
        rot: Rotation of the gate's passing frame with shape (3, 3).
        xy_low: Lower bounds of the start's x and y with shape (2,).
        xy_high: Upper bounds of the start's x and y with shape (2,).
        lateral: Shift of the start along the passing frame's y-axis (m), added to the offset.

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
    offset = offset + jnp.array([lateral, 0.0])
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
    """The race env as pure functions for PPO, with `n_envs` worlds of the config's drones each."""

    def __init__(
        self,
        config: ConfigDict,
        n_envs: int,
        seed: int,
        device: Literal["cpu", "gpu"] = "gpu",
        track_start_prob: float = TRACK_START_PROB,
        opponent: Opponent | None = None,
    ):
        """Build the core env from a race config.

        Args:
            config: Race config with control mode "attitude", single-drone (e.g.
                `real_track.toml`) or multi-drone (e.g. `multi_real_track.toml`).
            n_envs: Number of parallel worlds.
            seed: Seed of the env's randomization.
            device: Device of the env and the simulation.
            track_start_prob: Share of the episodes that start at the track's start (1 for
                evaluation), the others start mid-track.
            opponent: Optional controller of some of the drones; the others are trained.

        Raises:
            ValueError: If the control mode is not "attitude", or the opponent flies drones that
                do not exist or all drones.
        """
        freq, sensor_range, control_mode = race_settings(config)
        if control_mode != "attitude":
            raise ValueError("AC-MPC needs the attitude control mode")
        self.n_drones = len(config.env.track.drones)
        self.opponent = opponent
        opponent_drones = () if opponent is None else opponent.drones
        if not set(opponent_drones) <= set(range(self.n_drones)):
            raise ValueError(f"Opponent drones {opponent_drones} of {self.n_drones} drones")
        self.trained = tuple(d for d in range(self.n_drones) if d not in opponent_drones)
        if not self.trained:
            raise ValueError("The opponent flies all drones, none is left to train")
        self.core = RaceCoreEnv(
            n_envs=n_envs,
            n_drones=self.n_drones,
            freq=freq,
            sim_config=config.sim,
            sensor_range=sensor_range,
            track=config.env.track,
            control_mode=control_mode,
            disturbances=config.env.get("disturbances"),
            randomizations=config.env.get("randomizations"),
            seed=seed,
            max_episode_steps=MAX_EPISODE_STEPS,
            device=device,
        )
        self.n_envs = n_envs
        self.n_agents = n_envs * len(self.trained)
        # Rows of the trained drones among all drones (n_envs * n_drones, world-major)
        worlds = jnp.arange(n_envs)[:, None] * self.n_drones
        self._agent_rows = (worlds + jnp.array(self.trained)).reshape(-1)
        self.freq = freq
        self.dt = 1.0 / freq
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

        All drones of a world start before the same gate with the same distance, offset and speed,
        side by side `START_SPACING` apart along the gate's y-axis.

        Args:
            data: The env data, with the masked worlds just reset.
            mask: Freshly reset worlds with shape (n_envs,).

        Returns:
            The state of all worlds, with all agents racing.
        """
        n, n_drones = self.n_envs, self.n_drones
        key, key_share, key_gate, key_start = jax.random.split(data.sim_data.core.rng_key, 4)
        mid_track = mask & (jax.random.uniform(key_share, (n,)) >= self.track_start_prob)
        seq_index = jax.random.randint(key_gate, (n,), 1, self.n_gates)
        # The gates are the same for all drones of a world: take those of its first drone
        world_gates = jax.tree.map(lambda v: v[::n_drones], true_gates_obs(data))
        gate_pos, rot = jax.vmap(gate_pose)(world_gates, seq_index)
        lateral = (jnp.arange(n_drones) - (n_drones - 1) / 2) * START_SPACING
        low = self._limit_low[:2] + START_LIMIT_MARGIN
        high = self._limit_high[:2] - START_LIMIT_MARGIN

        def world_starts(key: Array, gate_pos: Array, rot: Array) -> tuple[Array, Array]:
            starts = jax.vmap(start_before_gate, in_axes=(None, None, None, None, None, 0))
            return starts(key, gate_pos, rot, low, high, lateral)

        pos, vel = jax.vmap(world_starts)(jax.random.split(key_start, n), gate_pos, rot)

        def put(old: Array, new: Array) -> Array:
            return jnp.where(mid_track[:, None, None], new, old)

        states = data.sim_data.states
        rotor_vel = states.rotor_vel
        if self._start_rotor_speed is not None:
            rotor_vel = put(rotor_vel, jnp.full((n, n_drones, 4), self._start_rotor_speed))
        hover_quat = jnp.broadcast_to(jnp.array([0.0, 0.0, 0.0, 1.0]), (n, n_drones, 4))
        states = states.replace(
            pos=put(states.pos, pos),
            vel=put(states.vel, vel),
            quat=put(states.quat, hover_quat),
            ang_vel=put(states.ang_vel, jnp.zeros((n, n_drones, 3))),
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
            max_height=data.sim_data.states.pos[..., 2].reshape(-1),
            racing=jnp.ones(n * n_drones, dtype=bool),
            new_episode=mask,
        )

    def observe(self, state: EnvState) -> tuple[Array, Array]:
        """Policy observations and MPC states of all agents.

        Args:
            state: The state of all worlds.

        Returns:
            Observations with shape (n_agents, N_OBS) and MPC states with shape (n_agents, 12).
        """
        drones = jax.tree.map(lambda v: v[self._agent_rows], agent_obs(state.data))
        return jax.vmap(policy_observation)(drones), jax.vmap(mpc_state)(drones)

    def active(self, state: EnvState) -> Array:
        """Whether each agent is still racing in its running episode, with shape (n_agents,)."""
        return state.racing[self._agent_rows]

    def step(self, state: EnvState, action: Array) -> tuple[EnvState, Array, StepInfo]:
        """Step all worlds, compute the rewards and reset the worlds whose agents are all done.

        Agents that are no longer racing get no reward and no events; their actions are ignored.
        The opponent's drones, if any, get the opponent's actions.

        Args:
            state: The state of all worlds.
            action: Actions [roll, pitch, yaw, thrust] of the agents with shape (n_agents, 4).

        Returns:
            The new state, the rewards with shape (n_agents,), and the agents' step outcome.
        """
        n, n_drones = self.n_envs, self.n_drones
        data = state.data
        racing = state.racing
        trained = jnp.array(self.trained)
        actions = jnp.zeros((n, n_drones, 4)).at[:, trained].set(action.reshape(n, -1, 4))
        if self.opponent is not None:
            opponent_actions = self.opponent.actions(
                obs(data), state.new_episode, racing.reshape(n, n_drones)
            )
            actions = actions.at[:, jnp.array(self.opponent.drones)].set(opponent_actions)
        before = true_gates_obs(data)
        target_index, _ = jax.vmap(target_gates)(before)
        target_pos, target_rot = jax.vmap(gate_pose)(before, target_index)
        prev_pos = before["pos"]
        n_before = before["n_gates_passed"]

        data, (_, _, terminated, _, _) = self.core._step(data, actions)

        terminated = terminated.reshape(-1)
        steps = jnp.repeat(data.steps, n_drones)
        from_start = jnp.repeat(state.from_start, n_drones)
        after = agent_obs(data)
        n_after = after["n_gates_passed"]
        finished = racing & (n_after >= self.n_gates)
        passed = racing & (n_after > n_before)
        outside = jax.vmap(outside_limits, in_axes=(0, None, None))(
            after["pos"], self._limit_low, self._limit_high
        )
        outside = racing & outside & ~terminated & ~finished
        crashed = (racing & terminated & ~finished) | outside
        crossed, radius = jax.vmap(plane_crossing)(prev_pos, after["pos"], target_pos, target_rot)
        missed = racing & crossed & (radius < MISS_RADIUS) & ~passed & ~crashed
        idle = (
            racing
            & from_start
            & (steps == TAKEOFF_STEPS)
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
        reward = jnp.where(racing, reward, 0.0)
        truncated = racing & (steps >= MAX_EPISODE_STEPS)
        done = crashed | finished | missed | idle | truncated
        rows = self._agent_rows
        info = StepInfo(
            done=done[rows],
            finished=finished[rows],
            crashed=crashed[rows],
            missed=missed[rows],
            idle=idle[rows],
            outside=outside[rows],
            truncated=(truncated & ~(crashed | finished | missed | idle))[rows],
            gates_passed=n_after[rows],
            steps=steps[rows],
            from_start=from_start[rows],
        )
        # Take ended drones out of the race; the env itself only disables crashed and finished ones
        disabled = data.disabled_drones | done.reshape(n, n_drones)
        data = _warp_disabled_drones(data.replace(disabled_drones=disabled))
        racing = racing & ~done
        world_done = ~racing.reshape(n, n_drones)[:, trained].any(axis=1)
        reset = jax.lax.cond(
            world_done.any(),
            lambda d: self._reset_worlds(d, world_done),
            lambda d: EnvState(d, state.from_start, max_height, racing, world_done),
            data,
        )
        drone_reset = jnp.repeat(world_done, n_drones)
        new_state = EnvState(
            data=reset.data,
            from_start=jnp.where(world_done, reset.from_start, state.from_start),
            max_height=jnp.where(drone_reset, reset.max_height, max_height),
            racing=drone_reset | racing,
            new_episode=world_done,
        )
        return new_state, reward[rows].astype(jnp.float32), info
