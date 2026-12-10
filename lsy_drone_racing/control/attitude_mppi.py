"""Sampling-based MPC (MPPI) for drone racing using the collective thrust and attitude interface.

The controller plans over the fitted second-order `so_rpy_rotor_drag` dynamics model, i.e. `so_rpy`
with a first-order lag on the collective thrust and a linear body-frame drag. At each step it
samples perturbed action sequences around a nominal sequence, simulates them in parallel, and
updates the nominal sequence with a cost-weighted average of the perturbations. Its parameters are
loaded from a config file and can be overridden per race config.

State and input conventions follow the attitude MPC controller, with the thrust state appended:

    x = [pos(3), rpy(3), vel(3), drpy(3), thrust(1)]  (thrust is the lagged collective thrust in N)
    u = [roll, pitch, yaw, thrust]  (thrust is the commanded total collective thrust in N)
"""

from __future__ import annotations

import time
from functools import partial
from typing import TYPE_CHECKING, Callable, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from crazyflow.dynamics import Dynamics, load_params
from crazyflow.dynamics.utils.rotation import ang_vel2rpy_rates
from scipy.spatial.transform import Rotation as R

from lsy_drone_racing.control import Controller
from lsy_drone_racing.control.mid_level.path_tracker import PathTracker
from lsy_drone_racing.control.mppi.config import MPPIConfig, load_mppi_config
from lsy_drone_racing.control.mppi.cost import (
    CheckTimes,
    CostGeometry,
    check_times,
    path_geometry,
    track_path_step,
    tracked_cost,
    trajectory_cost,
)
from lsy_drone_racing.control.mppi.dynamics import (
    TimeGrid,
    action_limits,
    build_grids,
    discretize,
    dynamics_step,
    geometric_steps,
    hover_thrust,
    resample_actions,
    rollout,
    select_grid,
    thrust_gain,
)
from lsy_drone_racing.control.mppi.feedback import (
    FeedbackModel,
    SubSteps,
    TrackingPath,
    at_checks,
    check_map,
    feedback_rollout,
    feedback_samples,
    first_action,
    target_speeds,
)
from lsy_drone_racing.control.mppi.sampling import gaussian_samples
from lsy_drone_racing.control.mppi.update import mppi_update
from lsy_drone_racing.control.mppi.visualization import RolloutPreview, Visualizer, rollout_preview
from lsy_drone_racing.control.planner.high_level_planner import SplinePlanner
from lsy_drone_racing.control.utils.utils import (
    drone_collision_radius,
    gate_geometry,
    obstacle_position_uncertainty,
    obstacle_radius,
)

if TYPE_CHECKING:
    from crazyflow import Sim
    from jax import Array
    from numpy.typing import NDArray

    from lsy_drone_racing.control.mppi.feedback import FeedbackRollout
    from lsy_drone_racing.control.utils.types import ObservationDict, SampleFunction


class StepInfo(NamedTuple):
    """What one MPPI step returns besides the action sequence, for logging and visualization.

    Only small values: everything returned is copied off the device every step, so the full
    rollouts stay inside the jitted step.
    """

    ess: Array  # effective sample size of the update
    lam: Array  # softmin temperature chosen for the update
    preview: RolloutPreview | None  # rollouts to draw, None when not rendering


def mppi_step(
    key: Array,
    x0: Array,
    U_nom: Array,
    u_prev: Array,
    gates: Array,
    target_gates: Array,
    path_window: Array,
    obstacles_pos: Array,
    obstacles_inflation: Array,
    dist_acc: Array,
    grid_index: Array,
    grid_index_prev: Array,
    *,
    sample_fn: SampleFunction,
    params: dict,
    grids: TimeGrid,
    n_sub: tuple[int, ...],
    path_reach: tuple[int, int],
    dt: float,
    cfg: MPPIConfig,
    cg: CostGeometry,
    sigma: Array,
    target_ess: float,
    render: bool,
) -> tuple[Array, Array, StepInfo]:
    """One MPPI step of the controller, meant to be jitted as a whole.

    Binds the step's data into the cost and the rollout, runs the MPPI update, and, when rendering,
    selects the rollouts to draw. The arguments before `*` change every step. Those
    after it are fixed for the controller's lifetime and bound with `functools.partial` before
    jitting, so they are compile-time constants: changing one requires a new jitted step.

    Args:
        key: JAX PRNG key for the sampling noise.
        x0: Current state [pos, rpy, vel, drpy, thrust] with shape (13,).
        U_nom: Action sequence of the last step on the last step's grid, with shape (H, 4).
        u_prev: Last applied action with shape (4,), for the smoothness cost.
        gates: Position and normal of every gate with shape (n_gates, 6), and the margin of its
            frame (n_gates, 7) with `costs.gate_margin`, see `gate_frame_cost`.
        target_gates: The next gates of the race with shape (n, 7), see `gate_miss_cost`.
        path_window: The reference path around the drone's progress with shape (P, 4).
        obstacles_pos: Obstacle positions with shape (n_obstacles, 3).
        obstacles_inflation: Largest offset in meters of every obstacle from its observed position
            with shape (n_obstacles,), 0 once its true position is revealed.
        dist_acc: Estimated disturbance acceleration in the world frame with shape (3,), zeros
            when the estimate is disabled.
        grid_index: Index of the time grid to plan on.
        grid_index_prev: Index of the time grid `U_nom` is on.
        sample_fn: Sampler of the action sequences, see `SampleFunction`.
        params: Drone parameters of the prediction model.
        grids: The prepared time grids, see `build_grids`.
        n_sub: Number of times every step is checked by the cost with shape (H,).
        path_reach: Number of path window points a check can reach, see `trajectory_cost`.
        dt: Control period in seconds.
        cfg: Parameters of the controller, for the cost and the progress tracking.
        cg: Sizes of the drone, the gates and the obstacles, see `CostGeometry`.
        sigma: Per-channel noise standard deviation with shape (4,), for the smoothness cost.
        target_ess: Desired effective sample size as a fraction of the number of samples.
        render: Whether to select the rollouts to draw (static).

    Returns:
        - U_new: The updated nominal action sequence with shape (H, 4).
        - action: The action to apply now with shape (4,), U_new[0].
        - info: ESS, temperature and, when rendering, the preview, see `StepInfo`.
    """
    grid = select_grid(grids, grid_index)
    U_nom = resample_actions(U_nom, select_grid(grids, grid_index_prev).dts, grid.dts, dt)
    sigma_steps = sigma * (dt / grid.dts[:, None]) ** cfg.sigma_dt_exponent

    cost_fn = partial(
        trajectory_cost,
        u_prev=u_prev,
        gates=gates,
        target_gates=target_gates,
        path_window=path_window,
        obstacles_pos=obstacles_pos,
        obstacles_inflation=obstacles_inflation,
        sigma=sigma,
        cc=cfg.costs,
        cg=cg,
        dts=grid.dts,
        ct=check_times(grid.dts, n_sub),
        dt_control=dt,
        max_speed=cfg.planner.progress_max_speed,
        progress_behind=cfg.planner.progress_behind,
        path_reach=path_reach,
    )
    rollout_fn = partial(rollout, params=params, dts=grid.dts, disc=grid.disc, dist_acc=dist_acc)

    U_new, info = mppi_update(
        key=key,
        x0=x0,
        U_nom=U_nom,
        sample_fn=partial(sample_fn, sigma=sigma_steps),
        cost_fn=cost_fn,
        rollout_fn=rollout_fn,
        target_ess=target_ess,
    )
    preview = rollout_preview(info, rollout_fn(x0, U_new)[..., :3]) if render else None
    return U_new, U_new[0], StepInfo(ess=info.ess, lam=info.lam, preview=preview)


def mppi_step_feedback(
    key: Array,
    x0: Array,
    U_nom: Array,
    u_prev: Array,
    gates: Array,
    target_gates: Array,
    path_window: Array,
    obstacles_pos: Array,
    obstacles_inflation: Array,
    dist_acc: Array,
    grid_index: Array,
    grid_index_prev: Array,
    *,
    sample_fn: SampleFunction,
    params: dict,
    grids: TimeGrid,
    sub_grids: TimeGrid,
    n_sub: tuple[int, ...],
    n_rollout_sub: tuple[int, ...],
    path_reach: tuple[int, int],
    rollout_path_reach: tuple[int, int],
    dt: float,
    cfg: MPPIConfig,
    cg: CostGeometry,
    sigma: Array,
    target_ess: float,
    render: bool,
    lo: Array,
    hi: Array,
    unroll: int = 1,
) -> tuple[Array, Array, StepInfo]:
    """One MPPI step with feedback sampling (`mppi/feedback.py`), meant to be jitted as a whole.

    As `mppi_step`, but `U_nom` holds the offsets from the tracking controller, and the rollouts
    run the controller at every sub-step. The offsets are warm-started with the factor
    `cfg.delta_decay`, and past the old horizon's end they are 0, so the tail falls back to the
    tracking controller alone.

    Args:
        key: JAX PRNG key for the sampling noise.
        x0: Current state with shape (13,).
        U_nom: Offsets of the last step on the last step's grid, with shape (H, 4).
        u_prev: Last applied action with shape (4,), for the smoothness cost.
        gates: Position and normal of every gate, see `mppi_step`.
        target_gates: The next gates of the race with shape (n, 7).
        path_window: The reference path around the drone's progress with shape (P, 4).
        obstacles_pos: Obstacle positions with shape (n_obstacles, 3).
        obstacles_inflation: Largest offset in meters of every obstacle with shape (n_obstacles,).
        dist_acc: Estimated disturbance acceleration with shape (3,).
        grid_index: Index of the time grid to plan on.
        grid_index_prev: Index of the time grid `U_nom` is on.
        sample_fn: Sampler of the offsets and feedback flags, see `feedback_samples`.
        params: Drone parameters of the prediction model.
        grids: The prepared time grids, see `build_grids`.
        sub_grids: The prepared sub-steps of every grid, see `build_grids`.
        n_sub: Number of checks per grid step with shape (H,).
        n_rollout_sub: Number of sub-steps per grid step with shape (H,), at most `n_sub`.
        path_reach: Number of path window points a check can reach.
        rollout_path_reach: Number of path window points a sub-step can reach.
        dt: Control period in seconds.
        cfg: Parameters of the controller.
        cg: Sizes of the drone, the gates and the obstacles.
        sigma: Per-channel noise standard deviation with shape (4,), for the smoothness cost.
        target_ess: Desired effective sample size as a fraction of the number of samples.
        render: Whether to select the rollouts to draw (static).
        lo: Lower input limits with shape (4,).
        hi: Upper input limits with shape (4,).
        unroll: Sub-steps per iteration of the rollouts' scan, see `feedback_rollout`.

    Returns:
        - U_new: The updated offsets with shape (H, 4).
        - action: The action to apply now, the controller's action plus the first offset, (4,).
        - info: ESS, temperature and, when rendering, the preview, see `StepInfo`.
    """
    fs = prepare_feedback_step(
        x0,
        U_nom,
        path_window,
        dist_acc,
        grid_index,
        grid_index_prev,
        params=params,
        grids=grids,
        sub_grids=sub_grids,
        n_sub=n_sub,
        n_rollout_sub=n_rollout_sub,
        path_reach=path_reach,
        rollout_path_reach=rollout_path_reach,
        dt=dt,
        cfg=cfg,
        sigma=sigma,
        lo=lo,
        hi=hi,
    )
    U_nom, sigma_steps, ct, path = fs.U_nom, fs.sigma_steps, fs.ct, fs.model.path
    n_lookahead = fs.model.n_lookahead
    rollout_fn = partial(feedback_rollout, sub=fs.sub, unroll=unroll, **fs.model._asdict())

    def cost_fn(r: FeedbackRollout, _sample: tuple[Array, Array]) -> Array:
        pos, s, dist_sq = fs.checked(r)
        return tracked_cost(
            pos,
            r.U,
            s,
            dist_sq,
            u_prev=u_prev,
            gates=gates,
            target_gates=target_gates,
            obstacles_pos=obstacles_pos,
            obstacles_inflation=obstacles_inflation,
            sigma=sigma,
            cc=cfg.costs,
            cg=cg,
            ct=ct,
            dt_control=dt,
        )

    U_new, info = mppi_update(
        key=key,
        x0=x0,
        U_nom=U_nom,
        sample_fn=partial(sample_fn, sigma=sigma_steps),
        cost_fn=cost_fn,
        rollout_fn=rollout_fn,
        target_ess=target_ess,
        averaged_fn=lambda r, _sample: r.offsets,
    )
    # The action of the mean rollout's first sub-step, without simulating the rest of it (a
    # sequential scan that costs a third of the step on the GPU)
    action = first_action(
        x0,
        U_new[0],
        path=path,
        lo=lo,
        hi=hi,
        params=params,
        fc=cfg.feedback,
        dist_acc=dist_acc,
        n_lookahead=n_lookahead,
    )
    preview = None
    if render:
        mean = rollout_fn(x0, (U_new, jnp.ones(())))
        preview = rollout_preview(info._replace(rollouts=info.rollouts.X), mean.X[..., :3])
    return U_new, action, StepInfo(ess=info.ess, lam=info.lam, preview=preview)


class FeedbackStep(NamedTuple):
    """What a feedback MPPI step prepares before sampling, see `prepare_feedback_step`."""

    U_nom: Array  # (H, 4) warm-started offsets on this step's grid
    sigma_steps: Array  # (H, 4) noise std per step
    ct: CheckTimes  # check times of the cost
    sub: SubSteps  # sub-steps of the rollouts
    model: FeedbackModel  # fixed data of the rollouts
    # Positions (S + 1, 3), progress (S,) and squared distance to the path (S,) at the check times
    checked: Callable[[FeedbackRollout], tuple[Array, Array, Array]]


def prepare_feedback_step(
    x0: Array,
    U_nom: Array,
    path_window: Array,
    dist_acc: Array,
    grid_index: Array,
    grid_index_prev: Array,
    *,
    params: dict,
    grids: TimeGrid,
    sub_grids: TimeGrid,
    n_sub: tuple[int, ...],
    n_rollout_sub: tuple[int, ...],
    path_reach: tuple[int, int],
    rollout_path_reach: tuple[int, int],
    dt: float,
    cfg: MPPIConfig,
    sigma: Array,
    lo: Array,
    hi: Array,
    speed: Array | None = None,
) -> FeedbackStep:
    """The grid, warm start, path and rollout data of one feedback step, see `mppi_step_feedback`.

    `speed` are the target speeds along the path window if already known, see `target_speeds`.
    """
    grid = select_grid(grids, grid_index)
    sub_grid = select_grid(sub_grids, grid_index)
    U_nom = cfg.delta_decay * resample_actions(
        U_nom, select_grid(grids, grid_index_prev).dts, grid.dts, dt, hold_last=False
    )
    sigma_steps = sigma * (dt / grid.dts[:, None]) ** cfg.sigma_dt_exponent
    ct = check_times(grid.dts, n_sub)

    geom = path_geometry(path_window)
    if speed is None:
        speed = target_speeds(geom, cfg.feedback, jnp.linalg.norm(x0[6:9]))
    path = TrackingPath(geom=geom, speed=speed)
    first = np.concatenate([[True] + [False] * (n - 1) for n in n_rollout_sub])
    sub = SubSteps(
        step=jnp.asarray(np.repeat(np.arange(len(n_rollout_sub)), n_rollout_sub)),
        first=jnp.asarray(first),
        dts=sub_grid.dts,
        disc=sub_grid.disc,
    )
    model = FeedbackModel(
        path=path,
        lo=lo,
        hi=hi,
        params=params,
        fc=cfg.feedback,
        dist_acc=dist_acc,
        max_speed=cfg.planner.progress_max_speed,
        progress_behind=cfg.planner.progress_behind,
        path_reach=rollout_path_reach,
        n_lookahead=int(round(cfg.feedback.lookahead / cfg.planner.progress_ds)),
    )
    if n_rollout_sub == n_sub:  # the sub-steps are the check times

        def checked(r: FeedbackRollout) -> tuple[Array, Array, Array]:
            return r.X[:, :3], r.s, r.dist_sq

    else:  # interpolated between the sub-steps
        cm = check_map(n_rollout_sub, n_sub)
        _, s0, dist_sq0 = track_path_step(
            geom, geom.start, x0[:3], 0.0, cfg.planner.progress_behind, *path_reach
        )

        def checked(r: FeedbackRollout) -> tuple[Array, Array, Array]:
            return at_checks(r, sub.dts, cm, s0, dist_sq0)

    return FeedbackStep(U_nom, sigma_steps, ct, sub, model, checked)


# Sub-steps per iteration of the feedback rollouts' scan. On the GPU (RTX 4080 SUPER, 16384
# samples), the whole step takes 11.8 ms with 1 (and the full mean rollout), 7.6 ms with 2, 7.0 ms
# with 3 and 4 (JWS-31). It changes the flights by float rounding only
FEEDBACK_UNROLL = 3


def _compiler_options() -> dict[str, str]:
    """XLA options for the jitted MPPI step.

    On the CPU, XLA hands some small reductions inside loops to YNNPACK (from 128 samples on). In
    the step, e.g. the distance to the path inside the `_track_path` scan, a YNNPACK call costs
    far more than the computation, so the step is about twice as fast without them. The results
    only change by float rounding.
    """
    if jax.default_backend() != "cpu":
        return {}
    return {"xla_cpu_experimental_ynn_fusion_type": ""}


class AttitudeMPPI(Controller):
    """Sampling-based MPC using the collective thrust and attitude interface."""

    def __init__(self, obs: dict[str, NDArray[np.floating]], info: dict, config: dict):
        """Initialize the controller.

        Args:
            obs: The initial observation of the environment's state.
            info: Additional environment information from the reset.
            config: The race configuration.
        """
        super().__init__(obs, info, config)

        cfg = self._cfg = load_mppi_config(overrides=config.controller.get("mppi", {}))
        self._params = load_params(Dynamics.so_rpy_rotor_drag, config.sim.drone)

        self._freq: float = config.env.freq
        self._dt: float = 1.0 / self._freq

        self._key = jax.random.key(cfg.rng_seed)
        # Warm start: hold hover thrust with level attitude
        self._U_hover = jnp.tile(
            jnp.array([0.0, 0.0, 0.0, hover_thrust(self._params)]), (cfg.horizon, 1)
        )
        if cfg.sampling not in ("open_loop", "feedback"):
            raise ValueError(f"Unknown sampling {cfg.sampling!r}, use 'open_loop' or 'feedback'")
        self._feedback = cfg.sampling == "feedback"
        # Feedback sampling plans offsets from the tracking controller, which start at 0
        self._U_nom = jnp.zeros_like(self._U_hover) if self._feedback else self._U_hover
        self._u_prev = self._U_hover[0]
        # The thrust is not observed, so it is estimated by passing the commands through the lag
        self._thrust = 0.0
        # Share of the gap to the command closed in one control step, as in the rollouts
        self._thrust_gain = float(thrust_gain(self._params, self._dt))

        self._finished = False

        self._tracker = PathTracker(
            SplinePlanner(obs, config),
            window_speed=cfg.planner.progress_max_speed,
            window_behind=cfg.planner.progress_behind,
            window_ahead=cfg.planner.progress_ahead,
            window_ds=cfg.planner.progress_ds,
        )

        # Largest offset of an obstacle from its nominal position, by which the obstacle cost
        # inflates every obstacle whose true position is not revealed yet
        self._obstacle_uncertainty = obstacle_position_uncertainty(config)

        # Prepared time grids, one per horizon length
        self._lengths = np.linspace(cfg.grid.min_length, cfg.grid.max_length, cfg.grid.n_lengths)
        steps = np.stack(
            [geometric_steps(cfg.horizon, cfg.grid.n_fine, self._dt, t) for t in self._lengths]
        )
        self._lengths = steps.sum(axis=1)
        self._grid_index = self._grid_index_prev = len(steps) - 1
        # Checks per step: enough for the longest grid, so that they are the same for all grids
        n_sub = tuple(int(n) for n in np.ceil(steps.max(axis=0) / cfg.grid.substep - 1e-4))
        max_check = max(steps.max(axis=0) / n_sub)  # longest time between two checks
        path_reach = (
            int(np.ceil(cfg.planner.progress_behind / cfg.planner.progress_ds)),
            int(np.ceil(cfg.planner.progress_max_speed * max_check / cfg.planner.progress_ds)),
        )
        self._path_reach_m = cfg.planner.progress_max_speed * self._lengths[-1]

        drone_radius = drone_collision_radius(config.sim.drone)
        cost_geometry = CostGeometry(
            drone_radius=drone_radius,
            gate=gate_geometry(),
            obstacle_contact=drone_radius + obstacle_radius(),
        )
        sigma = jnp.asarray(cfg.sigma, dtype=jnp.float32)  # noise std: r, p, y, thrust
        lo, hi = action_limits(self._params)

        common = {
            "params": self._params,
            "grids": build_grids(self._params, steps),
            "n_sub": n_sub,
            "path_reach": path_reach,
            "dt": self._dt,
            "cfg": self._cfg,
            "cg": cost_geometry,
            "sigma": sigma,
            "target_ess": cfg.target_ess,
            "render": config.sim.render,
        }
        if self._feedback:
            self._sample_fn = partial(
                feedback_samples,
                n_samples=cfg.n_samples,
                U_hover=self._U_hover,
                n_near=cfg.grid.n_fine,
                near_fraction=cfg.near_fraction,
            )
            # The rollouts are simulated in sub-steps of at most feedback_substep (substep if 0)
            fb_substep = cfg.grid.feedback_substep or cfg.grid.substep
            n_rollout_sub = tuple(
                min(int(n), m)
                for n, m in zip(np.ceil(steps.max(axis=0) / fb_substep - 1e-4), n_sub)
            )
            sub_steps = np.stack(
                [np.repeat(s / np.asarray(n_rollout_sub), n_rollout_sub) for s in steps]
            )
            max_sub = max(steps.max(axis=0) / n_rollout_sub)
            pl = cfg.planner
            # The fixed arguments of the step, also used by `MultiAgentMPPI`
            self._feedback_kwargs = {
                "sub_grids": build_grids(self._params, sub_steps),
                "n_rollout_sub": n_rollout_sub,
                "rollout_path_reach": (
                    path_reach[0],
                    int(np.ceil(pl.progress_max_speed * max_sub / pl.progress_ds)),
                ),
                "lo": lo,
                "hi": hi,
                "unroll": FEEDBACK_UNROLL,
                **common,
            }
            step_fn = partial(
                mppi_step_feedback, sample_fn=self._sample_fn, **self._feedback_kwargs
            )
        else:
            self._sample_fn = partial(
                gaussian_samples,
                n_samples=cfg.n_samples,
                lo=lo,
                hi=hi,
                U_hover=self._U_hover,
                n_near=cfg.grid.n_fine,
                near_fraction=cfg.near_fraction,
            )
            step_fn = partial(mppi_step, sample_fn=self._sample_fn, **common)
        self._step = jax.jit(step_fn, compiler_options=_compiler_options())

        # DEBUGGING INFO
        self._ess = float("nan")
        self._step_ms = []  # wall time of every MPPI update, for benchmarking
        self._lam = float("nan")  # softmin temperature, adapted every step to reach the target ESS

        self._visualizer = Visualizer(
            config.sim,
            cost_geometry.gate,
            cost_geometry.obstacle_contact + cfg.costs.obstacle_margin,
            self._tracker,
        )

        # Disturbance estimate and the one-step prediction it is updated from
        self._dist_cfg = cfg.disturbance
        self._dist_axes = np.asarray(cfg.disturbance.axes, dtype=np.float32)
        self._dist = np.zeros(3, dtype=np.float32)
        self._vel_pred = None  # velocity predicted for the next observation
        # The ground holds the drone before takeoff, which the model does not know about, so the
        # estimate is only updated once the drone is airborne
        self._z_takeoff = float(obs["pos"][2]) + 0.05
        # One step of the control period, the time until the next observation
        disc0 = jax.tree.map(lambda a: a[0], discretize(self._params, np.array([self._dt])))
        self._predict_vel = jax.jit(
            lambda x, u, d: dynamics_step(x, u, self._params, self._dt, disc0, d)[6:9]
        )

        # Initialize tracking
        self._tracker.update(obs, cfg.horizon, self._dt, self._path_reach_m)
        self._select_horizon(obs)
        self._grid_index_prev = self._grid_index

        # Warm-up call so the jit compilation happens here and not in the first control step
        jax.block_until_ready(self._run_step(self._key, obs))

    def compute_control(
        self, obs: ObservationDict, info: dict | None = None
    ) -> NDArray[np.floating]:
        """Compute the next roll, pitch, yaw and collective thrust command.

        Args:
            obs: The current observation of the environment.
            info: Optional additional information as a dictionary.

        Returns:
            The command [roll, pitch, yaw, thrust] as a numpy array.
        """
        # Correct the disturbance estimate with the error of the last step's prediction
        self._update_disturbance(obs)

        self._tracker.update(obs, self._cfg.horizon, self._dt, self._path_reach_m)
        self._select_horizon(obs)
        if self._tracker.progress >= self._tracker.reference.length:
            self._finished = True

        # Fresh noise every step: split the key, keep one half and use the other
        self._key, subkey = jax.random.split(self._key)
        t_start = time.perf_counter()
        U_new, action, step_info = jax.block_until_ready(self._run_step(subkey, obs))
        self._step_ms.append(1e3 * (time.perf_counter() - t_start))
        self._ess = float(step_info.ess)
        self._lam = float(step_info.lam)

        self._u_prev = action
        # Shifted to the next control step and its grid inside the next MPPI step
        self._U_nom = U_new
        self._grid_index_prev = self._grid_index
        action = np.asarray(action, dtype=np.float32)

        if self._dist_cfg.alpha > 0:
            # Prediction that the next step's `_update_disturbance` compares with the observation,
            # from the state this step planned from (before the thrust estimate advances)
            self._vel_pred = np.asarray(
                self._predict_vel(self._state(obs), jnp.asarray(action), jnp.asarray(self._dist))
            )

        self._thrust += self._thrust_gain * (action[3] - self._thrust)

        self._visualizer.update(obs, step_info.preview)

        return action

    def _update_disturbance(self, obs: ObservationDict):
        """Low-pass filter the velocity prediction error into a constant disturbance acceleration.

        This is the only correction of the nominal model (see `mppi/dynamics.py`). It absorbs
        constant or slowly drifting errors along the estimated axes: a mass other than nominal,
        a thrust offset between the model and the simulator or drone, battery sag. Zero-mean noise
        averages out, and errors of the attitude response are not captured.
        The loop over two control steps:
        1. The end of `compute_control` predicts the velocity at the next observation from the
           applied action, with the current estimate (`_vel_pred`).
        2. Here, at the start of the next step, the observed velocity is compared with it.

        The prediction already contains the current estimate, so its error is the part of the
        disturbance that is not yet explained: `d += alpha * (v_obs - v_pred) / dt`.
        """
        if self._dist_cfg.alpha <= 0 or self._vel_pred is None or obs["pos"][2] < self._z_takeoff:
            return
        residual = (np.asarray(obs["vel"]) - self._vel_pred) / self._dt
        self._dist = self._dist + self._dist_cfg.alpha * self._dist_axes * residual
        self._dist = np.clip(self._dist, -self._dist_cfg.max, self._dist_cfg.max).astype(np.float32)

    def step_callback(
        self,
        action: NDArray[np.floating],
        obs: ObservationDict,
        reward: float,
        terminated: bool,
        truncated: bool,
        info: dict,
    ) -> bool:
        """Check whether the controller is done: the path's end is reached or all gates passed.

        Returns:
            True if the controller is finished, False otherwise.
        """
        # `or`, not `|`: `|` binds tighter than `==` and compared `finished | n_passed` to the count
        return self._finished or int(obs["n_gates_passed"]) == len(obs["gate_sequence"])

    def render_callback(self, sim: Sim):
        """Draw the path and its window, the sampled rollouts by weight and the mean action path.

        Items that no longer fit into the viewer's scene are skipped, the rollouts first.
        """
        self._visualizer.draw(sim)

    def episode_callback(self):
        """Reset the internal state."""
        self._finished = False
        self._U_nom = jnp.zeros_like(self._U_hover) if self._feedback else self._U_hover
        self._u_prev = self._U_hover[0]
        self._thrust = 0.0
        self._dist = np.zeros(3, dtype=np.float32)
        self._vel_pred = None
        self._step_ms = []

    def _run_step(self, key: Array, obs: ObservationDict) -> tuple[Array, Array, StepInfo]:
        """Run one jitted MPPI step with the per-step data taken from the observation."""
        return self._step(
            key=key,
            x0=self._state(obs),
            U_nom=self._U_nom,
            u_prev=self._u_prev,
            gates=self._get_gates_pos_and_normal(obs),
            target_gates=self._target_gates(obs),
            path_window=jnp.asarray(self._tracker.path_window(), dtype=jnp.float32),
            obstacles_pos=jnp.asarray(obs["obstacles_pos"], dtype=jnp.float32),
            obstacles_inflation=jnp.asarray(
                np.where(obs["obstacles_visited"], 0.0, self._obstacle_uncertainty),
                dtype=jnp.float32,
            ),
            dist_acc=jnp.asarray(self._dist),
            grid_index=self._grid_index,
            grid_index_prev=self._grid_index_prev,
        )

    def _select_horizon(self, obs: ObservationDict):
        """Choose the shortest prepared horizon in which the required gates are reached."""
        self._grid_index = self._horizon_index(self._tracker, int(obs["n_gates_passed"]))

    def _horizon_index(self, tracker: PathTracker, n_gates_passed: int) -> int:
        """Index of the shortest prepared horizon in which a drone reaches the required gates."""
        gc = self._cfg.grid
        index = n_gates_passed + gc.n_gates - 1
        needed = tracker.distance_to_gate(index) / gc.gate_speed + gc.margin
        i = int(np.searchsorted(self._lengths, needed))
        return min(i, len(self._lengths) - 1)

    def _state(self, obs: ObservationDict, thrust: float | None = None) -> Array:
        """Convert an observation to the planning state [pos, rpy, vel, drpy, thrust].

        The thrust is not observed: the own estimate is used, or `thrust` if given. The model uses
        roll/pitch/yaw rates, the observation gives the body angular velocity.
        """
        thrust = self._thrust if thrust is None else thrust
        return jnp.asarray(self._state_np(obs, thrust))

    def _state_np(self, obs: ObservationDict, thrust: float) -> NDArray:
        """`_state` as a float32 numpy array, with the given thrust."""
        rpy = R.from_quat(obs["quat"]).as_euler("xyz")
        drpy = ang_vel2rpy_rates(obs["quat"], obs["ang_vel"])
        return np.concatenate((obs["pos"], rpy, obs["vel"], drpy, [thrust])).astype(np.float32)

    def _gates_np(self, obs: ObservationDict) -> NDArray:
        """`_get_gates_pos_and_normal` as a float32 numpy array, without device operations."""
        gates_normal = R.from_quat(obs["gates_quat"]).apply([1, 0, 0])
        columns = [obs["gates_pos"], gates_normal]
        if self._cfg.costs.gate_margin > 0:
            margin = np.where(obs["gates_visited"], 0.0, self._cfg.costs.gate_margin)
            columns.append(margin[:, None])
        return np.hstack(columns).astype(np.float32)

    def _get_gates_pos_and_normal(self, obs: ObservationDict) -> Array:
        """Return the position and the normal vector of every gate with shape (n_gates, 6).

        With `costs.gate_margin`, a seventh column holds the margin of every gate's frame: the
        margin while the gate's true pose is not revealed, 0 after.
        """
        # The gate normal is the gate's local x-axis in the world frame
        gates_normal = R.from_quat(obs["gates_quat"]).apply([1, 0, 0])
        if self._cfg.costs.gate_margin <= 0:
            return jnp.hstack([obs["gates_pos"], gates_normal])
        margin = np.where(obs["gates_visited"], 0.0, self._cfg.costs.gate_margin)
        return jnp.hstack([obs["gates_pos"], gates_normal, margin[:, None]]).astype(jnp.float32)

    def _target_gates(self, obs: ObservationDict) -> Array:
        """Position, normal in the passing direction and validity flag of the next gates, (n, 7)."""
        return jnp.asarray(self._target_gates_np(obs))

    def _target_gates_np(self, obs: ObservationDict) -> NDArray:
        """`_target_gates` as a numpy array."""
        targets = np.zeros((self._cfg.grid.n_gates, 7), dtype=np.float32)
        n_passed = int(obs["n_gates_passed"])
        for i in range(len(targets)):
            k = n_passed + i
            if n_passed < 0 or k >= len(obs["gate_sequence"]):
                break  # no such gate to miss, its validity flag stays 0
            gate = int(obs["gate_sequence"][k])
            direction = float(obs["gate_sequence_direction"][k])
            normal = direction * R.from_quat(obs["gates_quat"][gate]).apply([1.0, 0.0, 0.0])
            targets[i] = np.concatenate((obs["gates_pos"][gate], normal, [1.0]))
        return targets
