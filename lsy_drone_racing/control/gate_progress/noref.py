"""MPPI on the dense gate progress reward alone: no reference path, no tunnel, no progress state.

The rollouts sample only the commands [roll, pitch, yaw, thrust]. The cost of a rollout is

    -w_gate_progress * sum_k G_k + collision cost + command change and body rate costs,

with the accumulated gate progress G of `gate_progress/progress.py`: a passed gate keeps its full +1
at every later state. A crash is contact with a pole, a gate frame, the floor or the position
limits, or crossing the plane of one of the next gates outside its opening
(`mppi_mpcc.missed_gate_mask`). A crashed rollout stays where it crashed and pays w_crash on every
step from then on.

The rollouts use the `so_rpy_rotor_drag` model of `mppi/dynamics.py` and its conventions:

    x = [pos(3), rpy(3), vel(3), drpy(3), thrust(1)]  (thrust is the lagged collective thrust in N)
    u = [roll, pitch, yaw, thrust]  (thrust is the commanded total collective thrust in N)
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from crazyflow.dynamics import Dynamics, load_params
from scipy.spatial.transform import Rotation as R

from lsy_drone_racing.control.attitude_mppi_mpcc_pp import GATE_MARGIN
from lsy_drone_racing.control.gate_progress.progress import (
    accumulated_gate_progress,
    segment_starts,
)
from lsy_drone_racing.control.gate_progress.shape import SHAPES
from lsy_drone_racing.control.mpcc.config import VisualizationParams, weights_dict
from lsy_drone_racing.control.mpcc.mppi_mpcc import (
    OBSTACLE_CRASH_MARGIN,
    TAKEOFF_CLIMB,
    collision_cost,
    crash_mask,
    freeze_after_crash,
    missed_gate_mask,
    next_gates,
    planning_state,
    rollout_pos_limits,
)
from lsy_drone_racing.control.mppi.dynamics import action_limits, discretize, hover_thrust, rollout
from lsy_drone_racing.control.mppi.update import adaptive_lambda
from lsy_drone_racing.control.mppi.visualization import (
    N_VIS_BEST,
    N_VIS_RANDOM,
    RolloutPreview,
    Visualizer,
)
from lsy_drone_racing.control.utils.collision import obstacle_clearance
from lsy_drone_racing.control.utils.utils import (
    drone_collision_radius,
    gate_geometry,
    obstacle_position_uncertainty,
    obstacle_radius,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from crazyflow import Sim
    from jax import Array
    from numpy.typing import NDArray

    from lsy_drone_racing.control.mppi.dynamics import Discretization


@dataclass
class NoRefWeights:
    """Weights of the smoothness costs.

    Attributes:
        q_rates_rp: Weight of the squared roll and pitch rates in (rad/s)^-2.
        q_rates_yaw: Weight of the squared yaw rate in (rad/s)^-2.
        r_du: Weights of the squared change of each command (roll, pitch, yaw, thrust) between
            steps.
    """

    q_rates_rp: float
    q_rates_yaw: float
    r_du: list[float]


@dataclass
class NoRefCollision:
    """Obstacle and crash cost, see `mppi_mpcc.collision_cost`.

    Attributes:
        w_obs: Weight of the exponential cost on the clearance to the nearest obstacle pole.
        obstacle_sigma: Width in meters of that cost.
        w_crash: Cost of every step from a rollout's crash on.
    """

    w_obs: float
    obstacle_sigma: float
    w_crash: float


@dataclass
class NoRefSampling:
    """How the command sequences are sampled.

    Attributes:
        n_samples: Number of sampled sequences per control step.
        sigma_roll_pitch: Standard deviation of the roll and pitch command noise in rad.
        sigma_thrust: Standard deviation of the collective thrust command noise in N.
        target_ess: Desired effective sample size as a fraction of n_samples, which sets the
            softmin temperature, see `mppi/update.adaptive_lambda`.
    """

    n_samples: int
    sigma_roll_pitch: float
    sigma_thrust: float
    target_ess: float

    @property
    def sigma(self) -> Array:
        """Command noise per channel (roll, pitch, yaw, thrust) with shape (4,); yaw is fixed."""
        return jnp.array([self.sigma_roll_pitch, self.sigma_roll_pitch, 0.0, self.sigma_thrust])


@dataclass
class NoRefParams:
    """Parameters of the gate progress controllers without a reference.

    Attributes:
        shape: Name of the shape function, a key of `shape.SHAPES`.
        w_gate_progress: Reward per unit of gate progress and state.
        horizon: Number of planning steps of length 1 / env.freq.
        weights: Smoothness cost weights.
        collision: Obstacle and crash cost weights.
        sampling: Number of samples and noise levels.
        visualization: What is drawn when rendering. There is no reference path to draw.
    """

    shape: str
    w_gate_progress: float
    horizon: int
    weights: NoRefWeights
    collision: NoRefCollision
    sampling: NoRefSampling
    visualization: VisualizationParams


def noref_cost(
    X: Array, U: Array, u_prev: Array, progress: Array, weights: dict, w_gate_progress: float
) -> Array:
    """Smoothness costs minus the gate progress reward of a single rollout.

    Args:
        X: State trajectory with shape (H + 1, 13), held at the first crashed state.
        U: Command sequence with shape (H, 4).
        u_prev: Previous command with shape (4,).
        progress: Accumulated gate progress of every state with shape (H + 1,).
        weights: Smoothness weights by name, see `NoRefWeights`.
        w_gate_progress: Reward per unit of gate progress and state.

    Returns:
        The scalar cost.
    """
    roll_pitch_rates_cost = weights["q_rates_rp"] * jnp.sum(X[:, 9:11] ** 2)
    yaw_rate_cost = weights["q_rates_yaw"] * jnp.sum(X[:, 11] ** 2)
    command_change = jnp.diff(jnp.vstack((u_prev, U)), axis=0)
    command_cost = jnp.sum(weights["r_du"] * command_change**2)
    progress_reward = w_gate_progress * jnp.sum(progress)
    return roll_pitch_rates_cost + yaw_rate_cost + command_cost - progress_reward


class Scene(NamedTuple):
    """What the rollouts' cost needs to know about the track at the current step."""

    gates: Array  # (n_gates, 6) position and normal vector of every gate
    obstacles_pos: Array  # (n_obstacles, 3) obstacle positions
    # (n_obstacles,) extra obstacle radius in meters, see `obstacle_clearance`
    obstacles_inflation: Array
    pos_limits: Array  # (2, 3) lower and upper position limits
    # (n, 6) center and unit pass direction of the next gates, see `mppi_mpcc.next_gates`
    next_gates: Array
    next_gates_active: Array  # (n,) whether each of next_gates exists
    starts: Array  # (n, 3) start of the segment to each of next_gates, see `segment_starts`


def rollout_cost(
    X: Array,
    U: Array,
    u_prev: Array,
    scene: Scene,
    radii: tuple[float, float, float],
    weights: dict,
    collision_weights: dict,
    w_gate_progress: float,
    shape_fn: Callable[[Array], Array],
) -> Array:
    """Cost of a single rollout: smoothness, collision and crash costs minus the gate progress.

    Missing one of the next gates counts as a crash. A crashed rollout is held at its first
    crashed state, so it gains no gate progress from then on.

    Args:
        X: State trajectory with shape (H + 1, 13).
        U: Command sequence with shape (H, 4).
        u_prev: Previous command with shape (4,).
        scene: The track at the current step.
        radii: Collision radius of the drone, extra radius of the drone in the gate contact check,
            and collision radius of the obstacle poles, all in meters.
        weights: Smoothness weights by name, see `NoRefWeights`.
        collision_weights: Obstacle and crash cost weights by name, see `NoRefCollision`.
        w_gate_progress: Reward per unit of gate progress and state.
        shape_fn: Shape function h, see `gate_progress/shape.py`.

    Returns:
        The scalar cost.
    """
    drone_radius, gate_margin, pole_radius = radii
    radius = drone_radius + pole_radius
    clearance = obstacle_clearance(X[:, :3], scene.obstacles_pos, scene.obstacles_inflation, radius)
    crashed = crash_mask(
        X[:, :3],
        clearance - OBSTACLE_CRASH_MARGIN,
        scene.gates,
        scene.pos_limits,
        drone_radius + gate_margin,
    )
    crashed = crashed | missed_gate_mask(X[:, :3], scene.next_gates, scene.next_gates_active)
    X = freeze_after_crash(X, crashed)
    clearance = obstacle_clearance(X[:, :3], scene.obstacles_pos, scene.obstacles_inflation, radius)
    progress = accumulated_gate_progress(
        X[:, :3], scene.next_gates, scene.next_gates_active, scene.starts, shape_fn
    )
    cost = noref_cost(X, U, u_prev, progress, weights, w_gate_progress)
    return cost + collision_cost(clearance, crashed, collision_weights)


def noref_update(
    key: Array,
    x0: Array,
    U_nom: Array,
    u_prev: Array,
    scene: Scene,
    radii: tuple[float, float, float],
    params: dict,
    dt: float,
    disc: Discretization,
    n_samples: int,
    sigma: Array,
    target_ess: float,
    weights: dict,
    collision_weights: dict,
    w_gate_progress: float,
    shape_fn: Callable[[Array], Array],
) -> tuple[Array, ...]:
    """Perform one MPPI iteration on the gate progress cost.

    Args:
        key: JAX PRNG key.
        x0: Current state with shape (13,).
        U_nom: Nominal command sequence with shape (H, 4).
        u_prev: Previous command with shape (4,).
        scene: The track at the current step.
        radii: The radii of `rollout_cost`.
        params: Drone parameters of the `so_rpy_rotor_drag` model.
        dt: Integration step in seconds.
        disc: Discretization of the H steps of length dt, see `mppi/dynamics.discretize`.
        n_samples: Number of sampled sequences.
        sigma: Per-channel standard deviation of the command noise with shape (4,).
        target_ess: Desired effective sample size as a fraction of n_samples.
        weights: Smoothness weights by name, see `NoRefWeights`.
        collision_weights: Obstacle and crash cost weights by name, see `NoRefCollision`.
        w_gate_progress: Reward per unit of gate progress and state.
        shape_fn: Shape function h, see `gate_progress/shape.py`.

    Returns:
        - U_new: The updated command sequence with shape (H, 4).
        - ess: Effective sample size for debugging and logging.
        - lam: The chosen softmin temperature for debugging and logging.
        - vis_pos: Positions of the visualized rollouts with shape (N_VIS_BEST + N_VIS_RANDOM,
          H + 1, 3).
        - vis_weights: Softmin weights of the visualized rollouts.
        - mean_path: Positions of the rollout of `U_new` with shape (H + 1, 3).
    """
    horizon = len(U_nom)
    sampled_actions = U_nom + sigma * jax.random.normal(key, (n_samples, horizon, 4))
    sampled_actions = jnp.clip(sampled_actions, *action_limits(params))
    dts = jnp.full(horizon, dt)

    def simulate(U: Array) -> Array:
        return rollout(x0, U, params, dts, disc)

    rollouts = jax.vmap(simulate)(sampled_actions)

    def cost(X: Array, U: Array) -> Array:
        return rollout_cost(
            X, U, u_prev, scene, radii, weights, collision_weights, w_gate_progress, shape_fn
        )

    costs = jax.vmap(cost)(rollouts, sampled_actions)
    lam = adaptive_lambda(costs, target_ess)
    sample_weights = jax.nn.softmax(-costs / lam)
    ess = 1 / jnp.sum(sample_weights**2)
    U_new = jnp.sum(sample_weights[:, None, None] * sampled_actions, axis=0)

    best = jax.lax.top_k(-costs, N_VIS_BEST)[1]
    strided = jnp.arange(N_VIS_RANDOM) * (n_samples // N_VIS_RANDOM)
    vis_idx = jnp.concatenate((best, strided))
    mean_path = simulate(U_new)[:, :3]
    return U_new, ess, lam, rollouts[vis_idx, :, :3], sample_weights[vis_idx], mean_path


class NoRefMPPI:
    """MPPI on the gate progress cost, holding the optimizer state between control steps."""

    def __init__(self, obs: dict[str, NDArray[np.floating]], config: dict, params: NoRefParams):
        """Initialize the optimizer and compile the update.

        Args:
            obs: The initial observation, whose position starts the segment to the first gate.
            config: The race configuration.
            params: The controller's parameters.

        Raises:
            KeyError: If the shape is unknown.
        """
        if params.shape not in SHAPES:
            raise KeyError(f"Unknown gate progress shape: {params.shape}")
        self._dt = 1 / config.env.freq
        self._n_samples = params.sampling.n_samples
        self._sigma = params.sampling.sigma
        self._target_ess = params.sampling.target_ess
        self._dynamics = load_params(Dynamics.so_rpy_rotor_drag, config.sim.drone)
        self._disc = discretize(self._dynamics, np.full(params.horizon, self._dt))
        # The thrust is not observed, so it is estimated by passing the commands through the lag.
        # The drone starts on the ground with the motors off.
        self._thrust = 0.0

        self._pos_limits = rollout_pos_limits(config)
        # Until takeoff the floor carries the drone, which the model does not know, see
        # `mppi_mpcc.TAKEOFF_CLIMB`
        self._ground_pos_limits = self._pos_limits.at[0, 2].set(-jnp.inf)
        self._takeoff_height = float(obs["pos"][2]) + TAKEOFF_CLIMB
        self._airborne = False
        self._drone_radius = float(drone_collision_radius(config.sim.drone))
        self._obstacle_radius = float(obstacle_radius())
        self._obstacle_uncertainty = obstacle_position_uncertainty(config)
        self._start_pos = np.asarray(obs["pos"], dtype=np.float32)

        # The weights are compile-time constants: as traced inputs, they change the rounding of
        # the costs, and the closed loop amplifies that to different flights
        self._update = jax.jit(
            partial(
                noref_update,
                radii=(self._drone_radius, GATE_MARGIN, self._obstacle_radius),
                weights=weights_dict(params.weights),
                collision_weights=dataclasses.asdict(params.collision),
                w_gate_progress=params.w_gate_progress,
                shape_fn=SHAPES[params.shape],
            ),
            static_argnames=("n_samples",),
        )
        self._key = jax.random.key(0)
        # Warm start: hold hover thrust with level attitude
        self._U_nom = jnp.tile(
            jnp.array([0.0, 0.0, 0.0, hover_thrust(self._dynamics)]), (params.horizon, 1)
        )
        self._u_prev = self._U_nom[0]

        self._render = bool(config.sim.render)
        self._visualizer = Visualizer(
            config.sim,
            gate_geometry(),
            self._drone_radius + self._obstacle_radius,
            None,
            show_rollouts=params.visualization.rollouts,
            show_perception=params.visualization.perception,
        )

        # Warm-up call so the jit compilation happens here and not in the first control step
        self._run_update(self._key, obs)

    def _run_update(self, key: Array, obs: dict[str, NDArray[np.floating]]) -> tuple:
        """Run one MPPI iteration from the current observation."""
        # The gate normal is the gate's local x-axis in the world frame
        gates_normal = R.from_quat(obs["gates_quat"]).apply([1, 0, 0])
        gates, gates_active = next_gates(obs, gates_normal)
        starts = segment_starts(obs, self._start_pos, np.asarray(gates[:, :3]))
        pos_limits = self._pos_limits if self._airborne else self._ground_pos_limits
        return self._update(
            key,
            planning_state(obs, self._thrust),
            self._U_nom,
            self._u_prev,
            Scene(
                gates=jnp.asarray(np.hstack((obs["gates_pos"], gates_normal))),
                obstacles_pos=jnp.asarray(obs["obstacles_pos"]),
                obstacles_inflation=jnp.asarray(
                    np.where(obs["obstacles_visited"], 0.0, self._obstacle_uncertainty),
                    dtype=jnp.float32,
                ),
                pos_limits=pos_limits,
                next_gates=gates,
                next_gates_active=gates_active,
                starts=jnp.asarray(starts, dtype=jnp.float32),
            ),
            params=self._dynamics,
            dt=self._dt,
            disc=self._disc,
            n_samples=self._n_samples,
            sigma=self._sigma,
            target_ess=self._target_ess,
        )

    def compute_control(self, obs: dict[str, NDArray[np.floating]]) -> NDArray[np.floating]:
        """Compute the next roll, pitch, yaw and collective thrust command.

        Args:
            obs: The current observation of the environment.

        Returns:
            The command [roll, pitch, yaw, thrust] as a numpy array.
        """
        self._airborne = self._airborne or float(obs["pos"][2]) > self._takeoff_height
        self._key, subkey = jax.random.split(self._key)
        U_new, _, _, vis_pos, vis_weights, mean_path = self._run_update(subkey, obs)
        if self._render:
            self._visualizer.update(obs, RolloutPreview(vis_pos, vis_weights, mean_path))

        self._u_prev = U_new[0]
        # Shift by one step for the next call and repeat the last input to fill the end
        self._U_nom = jnp.concatenate((U_new[1:], U_new[-1:]))
        # Only the first input is applied, the rest is re-planned at the next step
        action = np.asarray(U_new[0], dtype=np.float32)
        # Propagate the thrust estimate with the model's first-order lag over one step
        self._thrust += float(self._disc.thrust_gain[0]) * (float(action[3]) - self._thrust)
        return action

    def render(self, sim: Sim):
        """Draw the rollouts, the mean path and the perception, as `visualization` selects."""
        self._visualizer.draw(sim)
