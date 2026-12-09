"""MPCC++ whose samples are offsets around a PD path follower.

MPCC++ (`mppi_mpcc.mppi_mpcc_update`) samples open-loop commands. Here, as in the longer-horizon
MPPI (`mppi/feedback.py`), every rollout runs a PD path follower and the samples are offsets
added to its commands:

    u = clip(m * pi(x, ref) + D_k, lo, hi)

pi (`mppi/feedback.tracking_action`) pursues the path point `lookahead` meters ahead of the
rollout's own progress along the path, at the PD's target speed (`mppi/feedback.target_speeds`).
The rollouts follow the path by default and the noise explores deviations from it. Everything else
is MPCC++'s: the horizon of 20 ms steps, the progress states with their sampled accelerations, the
cost and the crash checks (`mppi_mpcc.mpcc_rollout_cost`). The progress does not steer the PD; it
only enters the cost.

The update averages the offsets that were applied (`FeedbackRollout.offsets`) and the progress
accelerations that took effect. The offsets are warm-started shifted by one step, scaled by
`delta_decay`, with 0 at the end, so the tail falls back to the PD alone.
"""

from __future__ import annotations

import dataclasses
from functools import partial
from typing import TYPE_CHECKING, Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from crazyflow.dynamics import Dynamics, load_params
from scipy.spatial.transform import Rotation as R

from lsy_drone_racing.control.mpcc.mppi_mpcc import (
    MPPIMPCC,
    N_VIS_BEST,
    N_VIS_RANDOM,
    mpcc_rollout_cost,
    next_gates,
    progress_rollout,
)
from lsy_drone_racing.control.mpcc.path import path_lookup
from lsy_drone_racing.control.mppi.config import FeedbackConfig
from lsy_drone_racing.control.mppi.cost import path_geometry
from lsy_drone_racing.control.mppi.dynamics import action_limits, discretize, hover_thrust
from lsy_drone_racing.control.mppi.feedback import (
    SubSteps,
    TrackingPath,
    feedback_rollout,
    feedback_samples,
    target_speeds,
)
from lsy_drone_racing.control.mppi.update import adaptive_lambda
from lsy_drone_racing.control.mppi.visualization import RolloutPreview

if TYPE_CHECKING:
    from jax import Array
    from numpy.typing import NDArray

    from lsy_drone_racing.control.mpcc.config import PDMPCCPPParams, PDParams
    from lsy_drone_racing.control.mpcc.cost import ProgressLimits
    from lsy_drone_racing.control.mpcc.mppi_mpcc import CostFunction, MPCCObjective
    from lsy_drone_racing.control.mpcc.path import ArcLengthPath
    from lsy_drone_racing.control.mppi.dynamics import Discretization
    from lsy_drone_racing.control.planner.interface import GatePathPlanner

# The PD follows the path through a window of points around the drone's progress, as in
# `attitude_mppi.py`: spacing in meters, and the reach behind the progress in meters
WINDOW_DS = 0.05
WINDOW_BEHIND = 0.6
# The progress of a rollout along the window may advance at most this fast in m/s and go back at
# most PROGRESS_BEHIND meters from one step to the next, see `mppi/cost.track_path_step`
PROGRESS_MAX_SPEED = 10.0
PROGRESS_BEHIND = 0.1


def feedback_config(pd: PDParams) -> FeedbackConfig:
    """The PD's parameters in the form of `mppi/feedback.py`."""
    return FeedbackConfig(
        kp=tuple(pd.kp),
        kd=tuple(pd.kd),
        lookahead=pd.lookahead,
        v_max=pd.pd_v_max,
        a_lat_max=pd.pd_a_lat,
        a_brake=pd.pd_a_brake,
        max_tilt=pd.max_tilt,
        min_thrust_acc=pd.min_thrust_acc,
        a_accel=pd.pd_a_accel,
    )


def window_offsets(horizon: int, dt: float, lookahead: float) -> NDArray[np.floating]:
    """Offsets in meters of the path window's points from the drone's progress.

    The window reaches as far ahead as a rollout can progress over the horizon plus the PD's
    lookahead, so the pursued point stays inside it.
    """
    ahead = PROGRESS_MAX_SPEED * horizon * dt + lookahead + WINDOW_DS
    return np.arange(-WINDOW_BEHIND, ahead + 1e-9, WINDOW_DS, dtype=np.float32)


def path_window(path: ArcLengthPath, theta0: Array, offsets: Array) -> Array:
    """The path around the progress theta0, as `mppi/cost.path_geometry` takes it.

    Clipped to the path's start, where it repeats the first point, and continued straight along the
    final tangent past its end, so a rollout can progress beyond the last gate.

    Args:
        path: The path.
        theta0: The drone's progress in meters.
        offsets: Offsets of the points from theta0 in meters with shape (P,).

    Returns:
        (P, 4) positions and their progress relative to theta0 in meters.
    """
    s = jnp.maximum(theta0 + offsets, 0.0)
    points, tangents = path_lookup(path, jnp.minimum(s, path.length))
    points = points + jnp.maximum(s - path.length, 0.0)[:, None] * tangents
    return jnp.column_stack((points, s - theta0))


class PDUpdate(NamedTuple):
    """Result of `pd_mpcc_update`."""

    D: Array  # (H, 4) updated offsets
    dv_theta: Array  # (H,) updated progress accelerations
    action: Array  # (4,) action to apply now
    theta: Array  # (H + 1,) progress of the plan
    v_theta: Array  # (H + 1,) progress speed of the plan
    plan_path: Array  # (H + 1, 3) path positions at the plan's progress
    ess: Array  # effective sample size
    lam: Array  # softmin temperature
    vis_pos: Array  # (N_VIS_BEST + N_VIS_RANDOM, H + 1, 3) positions of the drawn rollouts
    vis_weights: Array  # softmin weights of the drawn rollouts
    mean_path: Array  # (H + 1, 3) positions of the rollout of the updated offsets


def pd_mpcc_update(
    key: Array,
    x0: Array,
    theta0: Array,
    v_theta0: Array,
    D_nom: Array,
    dv_theta_nom: Array,
    u_prev: Array,
    path: ArcLengthPath,
    speed_limit: Array,
    gates: Array,
    gates_revealed: Array,
    obstacles_pos: Array,
    obstacles_inflation: Array,
    pos_limits: Array,
    next_gates: Array,
    next_gates_active: Array,
    cost_inputs: dict,
    *,
    drone_radius: Array,
    gate_margin: Array,
    obstacle_radius: Array,
    cost_fn: CostFunction,
    limits: ProgressLimits,
    params: dict,
    fc: FeedbackConfig,
    lo: Array,
    hi: Array,
    U_hover: Array,
    offsets: Array,
    path_reach: tuple[int, int],
    n_lookahead: int,
    dt: float,
    disc: Discretization,
    n_samples: int,
    sigma: Array,
    sigma_dv_theta: float,
    target_ess: float,
    collision_weights: dict,
) -> PDUpdate:
    """One MPPI iteration of MPCC++ with samples around the PD path follower.

    The arguments before `*` change every step; the rest are fixed for the controller's lifetime
    and bound with `functools.partial` before jitting.

    Args:
        key: JAX PRNG key.
        x0: Current state with shape (13,).
        theta0: Current progress in meters.
        v_theta0: Current progress speed in m/s.
        D_nom: Nominal offsets from the PD with shape (H, 4).
        dv_theta_nom: Nominal progress accelerations with shape (H,).
        u_prev: Previous command with shape (4,).
        path: The path to follow.
        speed_limit: Speed profile of the progress on the path's grid, see `progress_rollout`.
        gates: Position and normal vector of every gate with shape (n_gates, 6).
        gates_revealed: Whether each gate's true pose is known, with shape (n_gates,).
        obstacles_pos: Obstacle positions with shape (n_obstacles, 3).
        obstacles_inflation: Extra obstacle radius in meters with shape (n_obstacles,).
        pos_limits: Lower and upper position limits of the rollouts with shape (2, 3).
        next_gates: The next gates of the sequence, see `mppi_mpcc.missed_gate_mask`.
        next_gates_active: Whether each of next_gates exists.
        cost_inputs: Weights and arrays passed on to cost_fn.
        drone_radius: Collision radius of the drone in meters.
        gate_margin: Extra radius in meters of the drone in the gate contact check.
        obstacle_radius: Collision radius of the obstacle poles in meters.
        cost_fn: The MPCC++ path-following cost of one rollout.
        limits: Limits of the progress states.
        params: Drone parameters of the prediction model.
        fc: The PD path follower.
        lo: Lower input limits with shape (4,).
        hi: Upper input limits with shape (4,).
        U_hover: Hover commands with shape (H, 4), the open-loop sample.
        offsets: Offsets of the path window's points from theta0 with shape (P,), see
            `window_offsets`.
        path_reach: Number of window points a step can reach behind and ahead.
        n_lookahead: Number of window points between the progress and the PD's reference.
        dt: Control period and step length in seconds.
        disc: Discretization of the H steps.
        n_samples: Number of samples.
        sigma: Per-channel standard deviation of the offset noise with shape (4,).
        sigma_dv_theta: Standard deviation of the progress acceleration noise.
        target_ess: Desired effective sample size as a fraction of n_samples.
        collision_weights: Obstacle and crash cost weights by name.

    Returns:
        The updated plan and what is drawn, see `PDUpdate`.
    """
    horizon = D_nom.shape[0]
    key_d, key_dv = jax.random.split(key)
    D, m = feedback_samples(
        key_d,
        D_nom,
        sigma=sigma * jnp.ones((horizon, 1)),
        n_samples=n_samples,
        U_hover=U_hover,
        n_near=0,
        near_fraction=0.0,
    )
    sampled_dv_theta = dv_theta_nom + sigma_dv_theta * jax.random.normal(
        key_dv, (n_samples, horizon)
    )
    sampled_dv_theta = jnp.clip(sampled_dv_theta, -limits.dv_max, limits.dv_max)

    geom = path_geometry(path_window(path, theta0, offsets))
    tracking_path = TrackingPath(geom, target_speeds(geom, fc, jnp.linalg.norm(x0[6:9])))
    sub = SubSteps(
        step=jnp.arange(horizon),
        first=jnp.ones(horizon, dtype=bool),
        dts=jnp.full(horizon, dt),
        disc=disc,
    )
    simulate = partial(
        feedback_rollout,
        x0,
        path=tracking_path,
        sub=sub,
        lo=lo,
        hi=hi,
        params=params,
        fc=fc,
        dist_acc=jnp.zeros(3),
        max_speed=PROGRESS_MAX_SPEED,
        progress_behind=PROGRESS_BEHIND,
        path_reach=path_reach,
        n_lookahead=n_lookahead,
    )
    rollouts = jax.vmap(simulate)((D, m))
    theta, v_theta, dv_theta = jax.vmap(
        progress_rollout, in_axes=(None, None, 0, None, None, None, None, None, None)
    )(theta0, v_theta0, sampled_dv_theta, path, speed_limit, gates, gates_revealed, dt, limits)

    rollout_cost = partial(
        mpcc_rollout_cost,
        u_prev=u_prev,
        path=path,
        cost_fn=cost_fn,
        cost_inputs=cost_inputs,
        gates=gates,
        obstacles_pos=obstacles_pos,
        obstacles_inflation=obstacles_inflation,
        pos_limits=pos_limits,
        drone_radius=drone_radius,
        gate_margin=gate_margin,
        obstacle_radius=obstacle_radius,
        collision_weights=collision_weights,
        next_gates=next_gates,
        next_gates_active=next_gates_active,
        gate_crossings=True,
    )
    costs = jax.vmap(rollout_cost)(rollouts.X, rollouts.U, theta, v_theta, dv_theta)

    lam = adaptive_lambda(costs, target_ess)
    weights = jax.nn.softmax(-costs / lam)
    D_new = jnp.sum(weights[:, None, None] * rollouts.offsets, axis=0)
    dv_theta_new = jnp.sum(weights[:, None] * dv_theta, axis=0)
    theta_plan, v_theta_plan, _ = progress_rollout(
        theta0, v_theta0, dv_theta_new, path, speed_limit, gates, gates_revealed, dt, limits
    )
    mean = simulate((D_new, jnp.float32(1.0)))

    best = jax.lax.top_k(-costs, N_VIS_BEST)[1]
    strided = jnp.arange(N_VIS_RANDOM) * (n_samples // N_VIS_RANDOM)
    vis_idx = jnp.concatenate((best, strided))
    return PDUpdate(
        D=D_new,
        dv_theta=dv_theta_new,
        action=mean.U[0],
        theta=theta_plan,
        v_theta=v_theta_plan,
        plan_path=path_lookup(path, theta_plan)[0],
        ess=1 / jnp.sum(weights**2),
        lam=lam,
        vis_pos=rollouts.X[vis_idx, :, :3],
        vis_weights=weights[vis_idx],
        mean_path=mean.X[:, :3],
    )


class PDMPPIMPCC(MPPIMPCC):
    """`MPPIMPCC` whose samples are offsets around a PD path follower, see the module docstring."""

    def __init__(
        self,
        obs: dict[str, NDArray[np.floating]],
        config: dict,
        planner: GatePathPlanner,
        objective: MPCCObjective,
        params: PDMPCCPPParams,
        **kwargs: Any,
    ):
        """Initialize the optimizer and compile the update.

        Args:
            obs: The initial observation of the environment's state.
            config: The race configuration.
            planner: Planner of the path to follow.
            objective: The MPCC++ objective, `cost_pp.CorridorObjective`.
            params: The controller's parameters.
            **kwargs: Further arguments of `MPPIMPCC`, except horizon, collision, sampling and
                visualization, which come from params.
        """
        dt = 1 / config.env.freq
        model = load_params(Dynamics.so_rpy_rotor_drag, config.sim.drone)
        lo, hi = action_limits(model)
        hover = jnp.array([0.0, 0.0, 0.0, hover_thrust(model)])
        fc = feedback_config(params.pd)
        self._delta_decay = params.delta_decay
        self._D_nom = jnp.zeros((params.horizon, 4))
        # The weights and sizes are compile-time constants, as in `MPPIMPCC`
        self._pd_update = jax.jit(
            partial(
                pd_mpcc_update,
                cost_fn=objective.cost_fn,
                limits=objective.limits,
                params=model,
                fc=fc,
                lo=lo,
                hi=hi,
                U_hover=jnp.tile(hover, (params.horizon, 1)),
                offsets=jnp.asarray(window_offsets(params.horizon, dt, fc.lookahead)),
                path_reach=(
                    int(np.ceil(PROGRESS_BEHIND / WINDOW_DS)),
                    int(np.ceil(PROGRESS_MAX_SPEED * dt / WINDOW_DS)),
                ),
                n_lookahead=int(round(fc.lookahead / WINDOW_DS)),
                dt=dt,
                disc=discretize(model, np.full(params.horizon, dt)),
                n_samples=params.sampling.n_samples,
                sigma=params.sampling.sigma,
                sigma_dv_theta=params.sampling.sigma_dv_theta,
                target_ess=params.sampling.target_ess,
                collision_weights=dataclasses.asdict(params.collision),
            )
        )
        super().__init__(
            obs,
            config,
            planner,
            objective,
            horizon=params.horizon,
            collision=params.collision,
            sampling=params.sampling,
            visualization=params.visualization,
            gate_crossings=True,
            **kwargs,
        )

    def _run_update(
        self, key: Array, obs: dict[str, NDArray[np.floating]], theta0: float
    ) -> PDUpdate:
        """Run one MPPI iteration from the current observation."""
        gates_normal = R.from_quat(obs["gates_quat"]).apply([1, 0, 0])
        gates, gates_active = next_gates(obs, gates_normal)
        return self._pd_update(
            key,
            self._state(obs),
            jnp.float32(theta0),
            jnp.float32(self._v_theta_pred),
            self._D_nom,
            self._dv_theta_nom,
            self._u_prev,
            self._path,
            self._objective.speed_limit,
            jnp.asarray(np.hstack((obs["gates_pos"], gates_normal))),
            jnp.asarray(obs["gates_visited"]),
            jnp.asarray(obs["obstacles_pos"]),
            jnp.asarray(
                np.where(obs["obstacles_visited"], 0.0, self._obstacle_uncertainty),
                dtype=jnp.float32,
            ),
            self._rollout_pos_limits(),
            gates,
            gates_active,
            self._objective.cost_inputs(obs),
            drone_radius=self._drone_radius,
            gate_margin=self._gate_margin,
            obstacle_radius=self._obstacle_radius,
        )

    def _update_and_act(
        self, key: Array, obs: dict[str, NDArray[np.floating]], theta0: float
    ) -> NDArray[np.floating]:
        """Run the MPPI update, keep its plan as the next warm start and return the action."""
        update = self._run_update(key, obs, theta0)
        if self._render:
            self._planned_path.update(
                self._reference, theta0, np.asarray(update.plan_path), np.asarray(update.theta)
            )
            preview = RolloutPreview(update.vis_pos, update.vis_weights, update.mean_path)
            self._visualizer.update(obs, preview)
        self._u_prev = update.action
        self._theta_pred = float(update.theta[1])
        self._v_theta_pred = float(update.v_theta[1])
        # Shift by one step; past the end, the PD alone
        D_shifted = jnp.concatenate((update.D[1:], jnp.zeros((1, 4))))
        self._D_nom = self._delta_decay * D_shifted
        self._dv_theta_nom = jnp.concatenate((update.dv_theta[1:], update.dv_theta[-1:]))
        return np.asarray(update.action, dtype=np.float32)
