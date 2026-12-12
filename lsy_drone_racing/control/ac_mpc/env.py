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

For the recurrent policy (`ppo_recurrent.py`), two-drone worlds can instead draw drone 1's role at
every reset (`opponent_mix`): self-play (the policy flies it, so both drones are agents), the
opponent (a fixed controller; with several, each world draws one of them), hover (`hover.py`: it
holds a point between drone 0's start and its next gate and is out only when hit), or a trained
recurrent policy (`opponents.RecurrentOpponent`). In mid-track starts against a fixed opponent, the
opponent starts `STAGGER` closer to the gate than drone 0, so that drone 0 has to overtake it.
Drone 1's agent rows are then inactive unless the world plays itself, and only drone 0 counts in the
step outcomes of the other worlds. Also at every reset, the two drones swap their start positions
with probability `swap_prob`, and with probability `thrust_scale_prob` one drone's thrust command is
scaled by a factor drawn from `THRUST_SCALE_RANGE` for the episode (a drained battery): drone 1's
against a fixed or recurrent opponent, a random drone's in self-play, none against a hovering one.

For an MPC with the so_rpy_rotor_drag model (`mpc_dynamics`), the env keeps an estimate of each
drone's delayed thrust from the thrust commands it applied, and appends it to the MPC state. With
`clearance`, coming closer to a gate or a pole than a margin (`clearance.too_close`, true poses)
also counts as a crash, so that the policy learns to keep away from them.

In two-drone worlds, `RewardConfig` can make a gate pass's reward depend on the lead over the other
drone (`race_gate_reward`) and add a bonus for outlasting it (`race_bonus`), except against a
hovering one, which does not race.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from crazyflow.dynamics import Dynamics, load_params

from lsy_drone_racing.control.ac_mpc.clearance import gate_stands, too_close
from lsy_drone_racing.control.ac_mpc.hover import hover_action, hover_point
from lsy_drone_racing.control.ac_mpc.model import (
    ROTOR_DRAG,
    SO_RPY,
    has_thrust_state,
    load_model_params,
    thrust_estimate_start,
    update_thrust_estimate,
)
from lsy_drone_racing.control.ac_mpc.observation import (
    gate_pose,
    mpc_state,
    policy_observation,
    target_gates,
)
from lsy_drone_racing.control.ac_mpc.opponent_obs import opponent_input
from lsy_drone_racing.control.ac_mpc.reward import (
    MISS_RADIUS,
    Events,
    RewardConfig,
    new_milestones,
    plane_crossing,
    race_bonus,
    race_gate_reward,
    step_reward,
)
from lsy_drone_racing.envs.race_core import (
    RaceCoreEnv,
    _update_visited_objects,
    _warp_disabled_drones,
    obs,
)

if TYPE_CHECKING:
    from crazyflow.sim.data import SimState
    from jax import Array
    from ml_collections import ConfigDict

    from lsy_drone_racing.control.ac_mpc.networks import Carry
    from lsy_drone_racing.control.ac_mpc.opponents import Opponent, RecurrentOpponent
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
# Roles of drone 1 in worlds with an opponent mix, as indices into `opponent_mix`
SELF_PLAY, FIXED_OPPONENT, HOVER, RECURRENT_OPPONENT = 0, 1, 2, 3
ROLE_NAMES = ("self_play", "fixed", "hover", "recurrent")
THRUST_SCALE_RANGE = (0.8, 1.0)  # Range [low, high) of a drained battery's thrust factor
# Mid-track starts against a fixed opponent: the opponent starts this much closer to the gate
# (range [low, high), m), but no closer to the gate's plane than STAGGER_GATE_MARGIN (m)
STAGGER = (0.3, 1.0)
STAGGER_GATE_MARGIN = 0.2


class EnvState(NamedTuple):
    """State of all worlds."""

    data: EnvData
    from_start: Array  # Whether the running episode started at the track's start (n_envs,)
    # Per drone (n_envs * n_drones,), world-major, including the opponent's drones:
    max_height: Array  # Highest height of the drone's running episode so far (m)
    racing: Array  # Whether the drone's episode is still running
    new_episode: Array  # Worlds whose episode started with the last step or reset (n_envs,)
    # Per world (n_envs,), only used with an opponent mix: role of drone 1 and its hover point
    opponent_kind: Array
    hover_target: Array  # (n_envs, 3)
    # Opponent network states of the recurrent opponent, leading axis n_envs; reset with episodes
    opponent_carry: Carry
    thrust_scale: Array  # Factor of each drone's thrust command in this episode (n_envs, n_drones)
    fixed_index: Array  # Which of the fixed opponents flies drone 1 of each world (n_envs,)
    # Estimated delayed thrust command of each drone (N), (n_envs * n_drones,), see `mpc_dynamics`
    thrust_estimate: Array


class RaceOutcome(NamedTuple):
    """What a step means for the race of each drone against the other drone of its world."""

    bonus: Array  # `race_bonus`
    won: Array  # Finished, and the other drone had not finished before
    collided: Array  # Crashed in the same step as the other drone
    opponent_crashed: Array  # The other, racing drone crashed and this one kept racing


class StepInfo(NamedTuple):
    """Per-agent outcome of one step, each (n_agents,); only racing agents have events."""

    done: Array
    finished: Array
    crashed: Array
    missed: Array
    idle: Array
    outside: Array  # Left the safety limits (also counted in `crashed`)
    too_close: Array  # Came closer to a gate or pole than the clearance (also in `crashed`)
    truncated: Array
    # Finished, and the other drone of the world (if any) had not finished before
    won: Array
    collided: Array  # Crashed in the same step as the other drone of the world
    opponent_crashed: Array  # The other, racing drone crashed and the agent kept racing
    role: Array  # Role of drone 1 of the agent's world (0 without an opponent mix)
    fixed_index: Array  # Which fixed opponent flies drone 1 of the agent's world (if its role)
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


def swap_drones(states: SimState, last_drone_pos: Array, swap: Array) -> tuple[SimState, Array]:
    """Swap the states of the two drones of some worlds, e.g. their start positions.

    Args:
        states: The simulator's drone states, each with leading axes (n_envs, 2).
        last_drone_pos: The env's last drone positions with shape (n_envs, 2, 3).
        swap: Worlds whose drones swap with shape (n_envs,).

    Returns:
        The drone states and last drone positions.
    """

    def swapped(x: Array) -> Array:
        mask = swap.reshape(-1, *([1] * (x.ndim - 1)))
        return jnp.where(mask, x[:, ::-1], x)

    return jax.tree.map(swapped, states), swapped(last_drone_pos)


def stagger_opponent(
    key: Array,
    states: SimState,
    last_drone_pos: Array,
    staggered: Array,
    gate_pos: Array,
    rot: Array,
) -> tuple[SimState, Array]:
    """Move drone 1 of the given worlds closer to its mid-track start's gate.

    The shift is drawn from `STAGGER` along the gate's passing direction and shortened so that the
    drone stays `STAGGER_GATE_MARGIN` before the gate's plane (no shift if it is closer already).
    The velocity stays as it is.

    Args:
        key: Random key.
        states: The simulator's drone states with leading axes (n_envs, 2).
        last_drone_pos: The env's last drone positions with shape (n_envs, 2, 3).
        staggered: Worlds whose drone 1 moves with shape (n_envs,).
        gate_pos: Center of each world's start gate with shape (n_envs, 3).
        rot: Rotation of each world's start gate passing frame with shape (n_envs, 3, 3).

    Returns:
        The drone states and last drone positions.
    """
    n = staggered.shape[0]
    shift = jax.random.uniform(key, (n,), minval=STAGGER[0], maxval=STAGGER[1])
    ahead = rot[:, :, 0]  # Passing direction in the world frame (n_envs, 3)
    before_gate = -jnp.sum((states.pos[:, 1] - gate_pos) * ahead, axis=-1)
    shift = jnp.clip(jnp.minimum(shift, before_gate - STAGGER_GATE_MARGIN), 0.0)
    shift = jnp.where(staggered, shift, 0.0)
    pos = states.pos.at[:, 1].add(shift[:, None] * ahead)
    return states.replace(pos=pos), last_drone_pos.at[:, 1].add(shift[:, None] * ahead)


def other_drone(x: Array) -> Array:
    """The value of the other drone of each world, for per-drone values of two-drone worlds.

    Args:
        x: Values with shape (n_envs * 2, ...), world-major.

    Returns:
        The other drone's values with the same shape.
    """
    return x.reshape(-1, 2, *x.shape[1:])[:, ::-1].reshape(x.shape)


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
        opponent: Opponent | tuple[Opponent, ...] | None = None,
        opponent_mix: tuple[float, float, float, float] | None = None,
        recurrent_opponent: RecurrentOpponent | None = None,
        swap_prob: float = 0.0,
        thrust_scale_prob: float = 0.0,
        rewards: RewardConfig = RewardConfig(),  # noqa: B008, immutable
        thrust_cap: float | None = None,
        mpc_dynamics: str = SO_RPY,
        clearance: tuple[float, float] | None = None,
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
            opponent: Optional controller of some of the drones; the others are trained. With an
                opponent mix, one or several controllers of drone 1 (the fixed opponents).
            opponent_mix: Optional shares of the worlds in which drone 1 plays itself, is flown by
                a fixed opponent (drawn per world), hovers, or is flown by `recurrent_opponent`;
                two-drone configs only.
            recurrent_opponent: Optional trained recurrent policy on drone 1, for the opponent mix.
            swap_prob: Probability that the two drones of a world swap their start positions.
            thrust_scale_prob: Probability of a world with a drained battery (opponent mix only).
            rewards: Weights of the reward terms; race bonuses need two drones.
            thrust_cap: Optional fraction of the thrust limit at which the trained drones' thrust
                commands are clipped in every world (a drone with less maximal thrust).
            mpc_dynamics: Prediction model of the policy's MPC, "so_rpy" or "so_rpy_rotor_drag";
                for the latter, the MPC states get the delayed thrust estimate as 13th entry.
            clearance: Optional smallest allowed clearance (m) of the drones to the gates and to
                the poles; coming closer counts as a crash.

        Raises:
            ValueError: If the control mode is not "attitude", the opponent flies drones that
                do not exist or all drones, several opponents come without an opponent mix, the
                opponent mix does not fit the config, or start swaps or thrust scaling are asked
                for without the drones they need.
        """
        freq, sensor_range, control_mode = race_settings(config)
        if control_mode != "attitude":
            raise ValueError("AC-MPC needs the attitude control mode")
        self.n_drones = len(config.env.track.drones)
        if opponent is None:
            opponent = ()
        self.fixed_opponents = opponent if isinstance(opponent, tuple) else (opponent,)
        if len(self.fixed_opponents) > 1 and opponent_mix is None:
            raise ValueError("Several opponents need an opponent mix")
        opponent = self.fixed_opponents[0] if self.fixed_opponents else None
        self.opponent = opponent
        opponent_drones = () if opponent is None else opponent.drones
        if not set(opponent_drones) <= set(range(self.n_drones)):
            raise ValueError(f"Opponent drones {opponent_drones} of {self.n_drones} drones")
        self.trained = tuple(d for d in range(self.n_drones) if d not in opponent_drones)
        if not self.trained:
            raise ValueError("The opponent flies all drones, none is left to train")
        self.opponent_mix = None
        self.recurrent_opponent = recurrent_opponent
        if opponent_mix is not None:
            self._check_opponent_mix(opponent_mix, recurrent_opponent)
            self.opponent_mix = jnp.asarray(opponent_mix, dtype=jnp.float32)
            self.trained = (0, 1)
            self._model = load_model_params(config.sim.drone)
        if swap_prob > 0 and self.n_drones != 2:
            raise ValueError(f"Start swaps need two drones, the config has {self.n_drones}")
        if thrust_scale_prob > 0 and opponent_mix is None:
            raise ValueError("Thrust scaling needs an opponent mix")
        self.swap_prob = swap_prob
        self.thrust_scale_prob = thrust_scale_prob
        self.rewards = rewards
        self.thrust_cap = thrust_cap
        self._thrust_limit = float(load_model_params(config.sim.drone).action_high[3])
        self.mpc_model = load_model_params(config.sim.drone, mpc_dynamics)
        # The thrust estimate always follows the rotor-drag model's lag; so_rpy MPCs ignore it
        self._thrust_model = load_model_params(config.sim.drone, ROTOR_DRAG)
        self.clearance = clearance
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
        n_track_gates = self.core.data.gates_pos.shape[1]
        self._gate_stands = jnp.asarray(gate_stands(self.core.sim.mj_model, n_track_gates))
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

    def _check_opponent_mix(
        self, mix: tuple[float, ...], recurrent_opponent: RecurrentOpponent | None
    ) -> None:
        """Raise a ValueError if the opponent mix does not fit the config and the opponents."""
        if self.n_drones != 2:
            raise ValueError(f"An opponent mix needs two drones, the config has {self.n_drones}")
        if len(mix) != len(ROLE_NAMES) or min(mix) < 0 or abs(sum(mix) - 1) > 1e-6:
            raise ValueError(f"Opponent mix {mix} needs four non-negative shares summing to 1")
        if not self.fixed_opponents and mix[FIXED_OPPONENT] > 0:
            raise ValueError("The opponent mix has fixed-opponent worlds but no opponent")
        if recurrent_opponent is None and mix[RECURRENT_OPPONENT] > 0:
            raise ValueError("The opponent mix has recurrent-opponent worlds but no such opponent")
        for opponent in self.fixed_opponents:
            if tuple(opponent.drones) != (1,):
                raise ValueError(f"With an opponent mix, opponents fly drone 1, not {opponent}")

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
        side by side `START_SPACING` apart along the gate's y-axis. Then the start positions of a
        share of the worlds are swapped, and, with an opponent mix, drone 1's role, its hover point
        and the thrust factors are drawn.

        Args:
            data: The env data, with the masked worlds just reset.
            mask: Freshly reset worlds with shape (n_envs,).

        Returns:
            The state of all worlds, with all agents racing; the recurrent opponent's LSTM states
            are zero (`step` resets them with each new episode).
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
        last_drone_pos = put(data.last_drone_pos, pos)
        if self.swap_prob > 0:
            key, key_swap = jax.random.split(key)
            swap = mask & (jax.random.uniform(key_swap, (n,)) < self.swap_prob)
            states, last_drone_pos = swap_drones(states, last_drone_pos, swap)
        kind = jnp.zeros(n, dtype=int)
        hover_target = jnp.zeros((n, 3))
        thrust_scale = jnp.ones((n, n_drones))
        fixed_index = jnp.zeros(n, dtype=int)
        if self.opponent_mix is not None:
            key, key_kind, key_hover, key_scale, key_fixed, key_stagger = jax.random.split(key, 6)
            kind = jax.random.choice(key_kind, len(ROLE_NAMES), (n,), p=self.opponent_mix)
            n_fixed = max(len(self.fixed_opponents), 1)
            fixed_index = jax.random.randint(key_fixed, (n,), 0, n_fixed)
            staggered = mid_track & (kind == FIXED_OPPONENT)
            states, last_drone_pos = stagger_opponent(
                key_stagger, states, last_drone_pos, staggered, gate_pos, rot
            )
            first_gate = jnp.where(mid_track, seq_index, 0)
            hover_target = self._hover_targets(key_hover, states.pos[:, 0], world_gates, first_gate)
            hovering = mask & (kind == HOVER)
            states, last_drone_pos = self._place_hovering(
                states, last_drone_pos, hovering, hover_target
            )
            thrust_scale = self._thrust_scales(key_scale, kind)
        core = data.sim_data.core.replace(rng_key=key)
        data = data.replace(
            sim_data=data.sim_data.replace(states=states, core=core),
            n_gates_passed=jnp.where(mid_track[:, None], seq_index[:, None], data.n_gates_passed),
            last_drone_pos=last_drone_pos,
        )
        return EnvState(
            data=_update_visited_objects(data),
            from_start=~mid_track,
            max_height=data.sim_data.states.pos[..., 2].reshape(-1),
            racing=jnp.ones(n * n_drones, dtype=bool),
            new_episode=mask,
            opponent_kind=kind,
            hover_target=hover_target,
            opponent_carry=self._opponent_start_carry(),
            thrust_scale=thrust_scale,
            fixed_index=fixed_index,
            thrust_estimate=thrust_estimate_start(
                self._thrust_model, jnp.repeat(mid_track, n_drones)
            ),
        )

    def _opponent_start_carry(self) -> Carry:
        """The recurrent opponent's network states at the start of an episode, in all worlds."""
        if self.recurrent_opponent is None:
            return jnp.zeros((self.n_envs, 1))
        start = self.recurrent_opponent.start_carry
        return jax.tree.map(lambda x: jnp.broadcast_to(x, (self.n_envs, *x.shape)), start)

    def _thrust_scales(self, key: Array, kind: Array) -> Array:
        """Thrust factors of the drones of each world for its new episode.

        With probability `thrust_scale_prob`, one drone gets a factor from `THRUST_SCALE_RANGE`:
        drone 1 if a fixed or recurrent opponent flies it, a random drone in self-play, and none if
        drone 1 hovers. All other drones keep their full thrust.

        Args:
            key: Random key.
            kind: Role of drone 1 of each world with shape (n_envs,).

        Returns:
            The factors with shape (n_envs, 2).
        """
        key_on, key_drone, key_factor = jax.random.split(key, 3)
        n = kind.shape[0]
        scaled = (jax.random.uniform(key_on, (n,)) < self.thrust_scale_prob) & (kind != HOVER)
        random_drone = jax.random.randint(key_drone, (n,), 0, 2)
        drone = jnp.where(kind == SELF_PLAY, random_drone, 1)
        low, high = THRUST_SCALE_RANGE
        factor = jax.random.uniform(key_factor, (n,), minval=low, maxval=high)
        hit = scaled[:, None] & (jnp.arange(2) == drone[:, None])
        return jnp.where(hit, factor[:, None], 1.0)

    def _hover_targets(
        self, key: Array, start: Array, world_gates: dict[str, Array], seq_index: Array
    ) -> Array:
        """Hover points of drone 1 between drone 0's start and its next gate, one per world.

        Args:
            key: Random key.
            start: Drone 0's start positions with shape (n_envs, 3).
            world_gates: Observation with the true gate poses, one row per world.
            seq_index: Index of drone 0's next gate in the gate sequence with shape (n_envs,).

        Returns:
            The hover points with shape (n_envs, 3).
        """
        gate_pos, rot = jax.vmap(gate_pose)(world_gates, seq_index)
        keys = jax.random.split(key, self.n_envs)
        points = jax.vmap(hover_point, in_axes=(0, 0, 0, 0, None, None))
        return points(keys, start, gate_pos, rot, self._limit_low, self._limit_high)

    def _place_hovering(
        self, states: Array, last_drone_pos: Array, hovering: Array, target: Array
    ) -> tuple[Array, Array]:
        """Put drone 1 of the hovering worlds at rest and level at its hover point.

        Args:
            states: The simulator's drone states.
            last_drone_pos: The env's last drone positions with shape (n_envs, n_drones, 3).
            hovering: Worlds whose drone 1 hovers with shape (n_envs,).
            target: Hover points with shape (n_envs, 3).

        Returns:
            The drone states and last drone positions.
        """

        def put(old: Array, new: Array) -> Array:
            return old.at[:, 1].set(jnp.where(hovering[:, None], new, old[:, 1]))

        rotor_vel = states.rotor_vel
        if self._start_rotor_speed is not None:
            rotor_vel = put(rotor_vel, jnp.full((self.n_envs, 4), self._start_rotor_speed))
        states = states.replace(
            pos=put(states.pos, target),
            vel=put(states.vel, jnp.zeros((self.n_envs, 3))),
            quat=put(
                states.quat, jnp.broadcast_to(jnp.array([0.0, 0.0, 0.0, 1.0]), (self.n_envs, 4))
            ),
            ang_vel=put(states.ang_vel, jnp.zeros((self.n_envs, 3))),
            rotor_vel=rotor_vel,
        )
        return states, put(last_drone_pos, target)

    def observe(self, state: EnvState) -> tuple[Array, Array]:
        """Policy observations and MPC states of all agents.

        Args:
            state: The state of all worlds.

        Returns:
            Observations with shape (n_agents, N_OBS) and MPC states with shape (n_agents, 12),
            or (n_agents, 13) with the delayed thrust estimate for a rotor-drag MPC.
        """
        rows = self._agent_rows
        drones = jax.tree.map(lambda v: v[rows], agent_obs(state.data))
        states = jax.vmap(mpc_state)(drones)
        if has_thrust_state(self.mpc_model):
            states = jnp.concatenate((states, state.thrust_estimate[rows, None]), axis=-1)
        return jax.vmap(policy_observation)(drones), states

    def observe_opponents(self, state: EnvState) -> tuple[Array, Array, Array]:
        """What each agent sees of the other drone of its world (two-drone configs only).

        Args:
            state: The state of all worlds.

        Returns:
            The opponent LSTM's inputs (not normalized) with shape (n_agents, N_OPP_OBS), whether
            the other drone is still racing with shape (n_agents,), and whether the agent's
            episode started with the last step or reset with shape (n_agents,).

        Raises:
            ValueError: If the worlds do not have exactly two drones.
        """
        if self.n_drones != 2:
            raise ValueError(f"Opponent observations need two drones, not {self.n_drones}")
        keys = ("pos", "vel", "quat", "ang_vel")
        world = {k: v for k, v in obs(state.data).items() if k in keys}
        own = jax.tree.map(lambda v: v.reshape(-1, *v.shape[2:]), world)
        other = jax.tree.map(lambda v: v[:, ::-1].reshape(-1, *v.shape[2:]), world)
        inputs = jax.vmap(opponent_input)(own, other)
        other_racing = state.racing.reshape(self.n_envs, 2)[:, ::-1].reshape(-1)
        new_episode = jnp.repeat(state.new_episode, 2)
        rows = self._agent_rows
        return inputs[rows], other_racing[rows], new_episode[rows]

    def _counted(self, opponent_kind: Array) -> Array:
        """Whether each drone counts as trained, with shape (n_envs * n_drones,).

        Without an opponent mix all drones do (the agent rows select the trained ones); with it,
        drone 1 only counts in self-play worlds.
        """
        counted = jnp.ones((self.n_envs, self.n_drones), dtype=bool)
        if self.opponent_mix is not None:
            counted = counted.at[:, 1].set(opponent_kind == SELF_PLAY)
        return counted.reshape(-1)

    def active(self, state: EnvState) -> Array:
        """Whether each agent is still racing in its running episode, with shape (n_agents,)."""
        return (state.racing & self._counted(state.opponent_kind))[self._agent_rows]

    def step(self, state: EnvState, action: Array) -> tuple[EnvState, Array, StepInfo]:
        """Step all worlds, compute the rewards and reset the worlds whose agents are all done.

        Agents that are no longer racing get no reward and no events; their actions are ignored.
        The opponent's drones, if any, get the opponent's actions. The trained drones' thrust
        commands are clipped at `thrust_cap`, if set, and all thrust commands are scaled by the
        episode's thrust factors.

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
        if self.thrust_cap is not None:
            actions = actions.at[:, trained, 3].min(self.thrust_cap * self._thrust_limit)
        # The policy knows its own commands, but not the battery's thrust factor
        thrust_estimate = update_thrust_estimate(
            state.thrust_estimate, actions[..., 3].reshape(-1), self._thrust_model, self.dt
        )
        opponent_carry = state.opponent_carry
        if self.opponent_mix is not None:
            actions, opponent_carry = self._mixed_actions(state, actions)
            actions = actions.at[..., 3].multiply(state.thrust_scale)
        elif self.opponent is not None:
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
        close = jnp.zeros_like(outside)
        if self.clearance is not None:
            close = jax.vmap(too_close, in_axes=(0, 0, 0, None, 0, None, None))(
                after["pos"],
                jnp.repeat(data.gates_pos, n_drones, axis=0),
                jnp.repeat(data.gates_quat, n_drones, axis=0),
                self._gate_stands,
                jnp.repeat(data.obstacles_pos, n_drones, axis=0),
                *self.clearance,
            )
            close = racing & close & ~terminated & ~finished
        crashed = (racing & terminated & ~finished) | outside | close
        crossed, radius = jax.vmap(plane_crossing)(prev_pos, after["pos"], target_pos, target_rot)
        missed = racing & crossed & (radius < MISS_RADIUS) & ~passed & ~crashed
        idle = (
            racing
            & from_start
            & (steps == TAKEOFF_STEPS)
            & (after["pos"][:, 2] < TAKEOFF_HEIGHT)
            & ~crashed
        )
        if self.opponent_mix is not None:  # Hovering drones are out only when hit
            hovering = jnp.zeros((n, n_drones), dtype=bool)
            hovering = hovering.at[:, 1].set(state.opponent_kind == HOVER).reshape(-1)
            missed = missed & ~hovering
            idle = idle & ~hovering
        events = Events(passed=passed, finished=finished, crashed=crashed, missed=missed, idle=idle)
        height = after["pos"][:, 2]
        climb = jax.vmap(new_milestones)(state.max_height, height)
        max_height = jnp.maximum(state.max_height, height)
        pass_reward = self._pass_rewards(state, events, n_before, n_after)
        reward = jax.vmap(step_reward, in_axes=(0, 0, 0, 0, 0, 0, None, 0))(
            prev_pos,
            after["pos"],
            target_pos,
            after["ang_vel"],
            climb,
            events,
            self.rewards.crash,
            pass_reward,
        )
        truncated = racing & (steps >= MAX_EPISODE_STEPS)
        done = crashed | finished | missed | idle | truncated
        race = self._race_outcome(state, events, n_before)
        reward = jnp.where(racing, reward + race.bonus, 0.0)
        rows = self._agent_rows
        counted = self._counted(state.opponent_kind)
        info = StepInfo(
            done=(done & counted)[rows],
            finished=(finished & counted)[rows],
            crashed=(crashed & counted)[rows],
            missed=(missed & counted)[rows],
            idle=(idle & counted)[rows],
            outside=(outside & counted)[rows],
            too_close=(close & counted)[rows],
            truncated=(truncated & ~(crashed | finished | missed | idle) & counted)[rows],
            won=(race.won & counted)[rows],
            collided=(race.collided & counted)[rows],
            opponent_crashed=(race.opponent_crashed & counted)[rows],
            role=jnp.repeat(state.opponent_kind, n_drones)[rows],
            fixed_index=jnp.repeat(state.fixed_index, n_drones)[rows],
            gates_passed=n_after[rows],
            steps=steps[rows],
            from_start=from_start[rows],
        )
        # Take ended drones out of the race; the env itself only disables crashed and finished ones
        disabled = data.disabled_drones | done.reshape(n, n_drones)
        data = _warp_disabled_drones(data.replace(disabled_drones=disabled))
        racing = racing & ~done
        world_done = ~(racing & counted).reshape(n, n_drones)[:, trained].any(axis=1)
        reset = jax.lax.cond(
            world_done.any(),
            lambda d: self._reset_worlds(d, world_done),
            lambda d: state._replace(data=d, max_height=max_height, racing=racing),
            data,
        )
        drone_reset = jnp.repeat(world_done, n_drones)
        new_state = EnvState(
            data=reset.data,
            from_start=jnp.where(world_done, reset.from_start, state.from_start),
            max_height=jnp.where(drone_reset, reset.max_height, max_height),
            racing=drone_reset | racing,
            new_episode=world_done,
            opponent_kind=jnp.where(world_done, reset.opponent_kind, state.opponent_kind),
            hover_target=jnp.where(world_done[:, None], reset.hover_target, state.hover_target),
            opponent_carry=opponent_carry,
            thrust_scale=jnp.where(world_done[:, None], reset.thrust_scale, state.thrust_scale),
            fixed_index=jnp.where(world_done, reset.fixed_index, state.fixed_index),
            thrust_estimate=jnp.where(drone_reset, reset.thrust_estimate, thrust_estimate),
        )
        return new_state, reward[rows].astype(jnp.float32), info

    def _rival(self, state: EnvState) -> Array | bool:
        """Whether the other drone of each drone's world races, (n_envs * n_drones,) or True.

        A hovering drone 1 does not race; without an opponent mix, every other drone races.
        """
        if self.opponent_mix is None:
            return True
        return jnp.repeat(state.opponent_kind != HOVER, 2)

    def _pass_rewards(
        self, state: EnvState, events: Events, n_before: Array, n_after: Array
    ) -> Array:
        """Reward of a gate pass or the finish of each drone in this step (`race_gate_reward`).

        Args:
            state: The state of all worlds before the step.
            events: What happened to each drone in the step, each (n_envs * n_drones,).
            n_before: Gates each drone had passed before the step.
            n_after: Gates each drone has passed after the step.

        Returns:
            The rewards with shape (n_envs * n_drones,), only meaningful for passes.
        """
        if self.n_drones == 2:
            opp_in_race = other_drone(state.racing) & self._rival(state)
            lead_before = n_before - other_drone(n_before)
            lead_after = n_after - other_drone(n_after)
        else:
            opp_in_race = jnp.zeros_like(events.finished)
            lead_before = lead_after = jnp.zeros_like(n_after)
        gate_reward = jax.vmap(race_gate_reward, in_axes=(0, 0, 0, 0, None))
        return gate_reward(lead_before, lead_after, opp_in_race, events.finished, self.rewards)

    def _race_outcome(self, state: EnvState, events: Events, n_before: Array) -> RaceOutcome:
        """Race bonuses and outcomes of every drone against the other drone of its world.

        Without a second drone, a finish is a win and there are no bonuses. A hovering drone 1
        does not race: drone 0 gets no bonus for its crash.

        Args:
            state: The state of all worlds before the step.
            events: What happened to each drone in the step, each (n_envs * n_drones,).
            n_before: Gates each drone had passed before the step.

        Returns:
            The outcome, each with shape (n_envs * n_drones,).
        """
        if self.n_drones != 2:
            no = jnp.zeros_like(events.finished)
            return RaceOutcome(jnp.zeros(no.shape), events.finished, no, no)
        opp_crashed = other_drone(events.crashed) & self._rival(state)
        survived = state.racing & ~(events.crashed | events.missed | events.idle)
        bonus = jax.vmap(race_bonus, in_axes=(0, 0, None))(survived, opp_crashed, self.rewards)
        opp_finished_before = other_drone(n_before >= self.n_gates)
        return RaceOutcome(
            bonus=bonus,
            won=events.finished & ~opp_finished_before,
            collided=events.crashed & other_drone(events.crashed),
            opponent_crashed=opp_crashed & survived,
        )

    def _mixed_actions(self, state: EnvState, actions: Array) -> tuple[Array, Carry]:
        """Drone 1's actions by its role in each world: policy, fixed or recurrent opponent, hover.

        With several fixed opponents, all of them act in every world, and each world takes the
        actions of the one it drew.

        Args:
            state: The state of all worlds before the step.
            actions: Actions of all drones with shape (n_envs, 2, 4), drone 1's from the policy.

        Returns:
            The actions with drone 1's replaced in the worlds of the other roles, and the recurrent
            opponent's network states after the step.
        """
        world_obs = obs(state.data)
        drone_1 = actions[:, 1]
        if self.fixed_opponents:
            racing = state.racing.reshape(self.n_envs, self.n_drones)
            every = jnp.stack(
                [o.actions(world_obs, state.new_episode, racing) for o in self.fixed_opponents]
            )[:, :, 0]
            fixed = every[state.fixed_index, jnp.arange(self.n_envs)]
            drone_1 = jnp.where((state.opponent_kind == FIXED_OPPONENT)[:, None], fixed, drone_1)
        hover_obs = {k: world_obs[k][:, 1] for k in ("pos", "vel", "quat")}
        hover = jax.vmap(hover_action, in_axes=(0, 0, None))(
            hover_obs, state.hover_target, self._model
        )
        drone_1 = jnp.where((state.opponent_kind == HOVER)[:, None], hover, drone_1)
        carry = state.opponent_carry
        if self.recurrent_opponent is not None:
            racing = state.racing.reshape(self.n_envs, self.n_drones)
            recurrent, carry = self.recurrent_opponent.actions(
                world_obs, state.new_episode, racing, carry
            )
            is_recurrent = (state.opponent_kind == RECURRENT_OPPONENT)[:, None]
            drone_1 = jnp.where(is_recurrent, recurrent, drone_1)
        return actions.at[:, 1].set(drone_1), carry
