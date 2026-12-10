"""MPPI that plans against another drone, predicted with its own MPPI in the same jitted call.

The other drone (the opponent) is a black box. As a proxy for its intent, it is predicted with this
controller's racing cost, from its observed state: an MPPI of its own with fewer samples
(`multi_agent.opponent_samples`), warm-started from its own shifted plan. Both drones' samples are
simulated in one scan over the sub-steps (`joint_feedback_rollouts`), so the opponent adds
computation per sub-step but no sequential sub-steps, which is where the step's time goes.

Each drone is scored against the other's plan of the last step (a simultaneous, Jacobi-style
update): the ego against the opponent's predicted plan, the opponent against the ego's. The warm
start carries the back and forth over the steps; there is no iteration within a step. The costs on
top of the racing cost are in `mppi/multi_agent.py`.

The controller follows the multi-drone convention of `scripts/multi_sim.py`: it gets the
observation of all drones with a leading drone axis and its own index in `info["rank"]`. With
`multi_agent.enabled` false, a single-drone observation, or once the opponent is out of the race,
it flies exactly as `AttitudeMPPI`. Only feedback sampling is supported, and two drones.
"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from lsy_drone_racing.control.attitude_mppi import (
    AttitudeMPPI,
    StepInfo,
    _compiler_options,
    prepare_feedback_step,
)
from lsy_drone_racing.control.mid_level.path_tracker import PathTracker
from lsy_drone_racing.control.mppi.cost import path_geometry, tracked_cost
from lsy_drone_racing.control.mppi.feedback import (
    feedback_samples,
    first_action,
    joint_feedback_rollouts,
    target_speeds,
)
from lsy_drone_racing.control.mppi.multi_agent import (
    OtherPlan,
    constant_velocity_plan,
    interaction_cost,
    mean_plan,
    plan_at,
    progress_on_path,
)
from lsy_drone_racing.control.mppi.update import weighted_averages
from lsy_drone_racing.control.planner.high_level_planner import SplinePlanner

if TYPE_CHECKING:
    from jax import Array
    from numpy.typing import NDArray

    from lsy_drone_racing.control.mppi.config import MPPIConfig
    from lsy_drone_racing.control.mppi.cost import CostGeometry
    from lsy_drone_racing.control.utils.types import ObservationDict

# A drone that is out of the race is moved below the ground (`race_core._warp_disabled_drones`)
OUT_OF_RACE_Z = -0.5


class AgentData(NamedTuple):
    """The per-step data of one drone's MPPI, see `mppi_step_feedback` for every field."""

    x0: Array
    U_nom: Array
    u_prev: Array
    gates: Array
    target_gates: Array
    path_window: Array
    obstacles_pos: Array
    obstacles_inflation: Array
    dist_acc: Array
    grid_index: Array
    grid_index_prev: Array


class AgentResult(NamedTuple):
    """What the joint step returns per drone."""

    U_new: Array  # (H, 4) updated offsets
    action: Array  # (4,) action to apply now
    plan: OtherPlan  # predicted positions, with times relative to the next step
    ess: Array
    lam: Array


def multi_agent_step(
    key: Array,
    agents: tuple[AgentData, ...],
    others: tuple[OtherPlan, ...],
    *,
    sample_fns: tuple,
    params: dict,
    grids: object,
    sub_grids: object,
    n_sub: tuple[int, ...],
    n_rollout_sub: tuple[int, ...],
    path_reach: tuple[int, int],
    rollout_path_reach: tuple[int, int],
    dt: float,
    cfg: MPPIConfig,
    cg: CostGeometry,
    sigma: Array,
    target_ess: float,
    lo: Array,
    hi: Array,
    unroll: int = 1,
    render: bool = False,
) -> tuple[AgentResult, ...]:
    """One feedback MPPI step of several drones in one call, meant to be jitted as a whole.

    Every drone's step is `mppi_step_feedback` with the cost of `interaction_cost` against the
    other drone's plan added, but their rollouts run in one scan.

    Args:
        key: PRNG key of the step, split into one per drone.
        agents: The per-step data of every drone.
        others: For every drone, the other drone's plan to score its rollouts against, with times
            relative to this step.
        sample_fns: Sampler of every drone, see `feedback_samples`; their sample counts may differ.
        params: Drone parameters of the prediction model, as for `mppi_step_feedback`.
        grids: The prepared time grids.
        sub_grids: The prepared sub-steps of every grid.
        n_sub: Number of checks per grid step.
        n_rollout_sub: Number of sub-steps per grid step.
        path_reach: Number of path window points a check can reach.
        rollout_path_reach: Number of path window points a sub-step can reach.
        dt: Control period in seconds.
        cfg: Parameters of the controller, shared by the drones.
        cg: Sizes of the drone, the gates and the obstacles.
        sigma: Per-channel noise standard deviation with shape (4,).
        target_ess: Desired effective sample size as a fraction of every drone's samples.
        lo: Lower input limits with shape (4,).
        hi: Upper input limits with shape (4,).
        unroll: Sub-steps per iteration of the rollouts' scan.
        render: Ignored; no rollouts are drawn.

    Returns:
        The result of every drone.
    """
    keys = jax.random.split(key, len(agents)) if len(agents) > 1 else key[None]
    # The target speeds' backward pass is a sequential scan over the window: one for all drones
    geoms = jax.vmap(path_geometry)(jnp.stack([a.path_window for a in agents]))
    v0 = jnp.stack([jnp.linalg.norm(a.x0[6:9]) for a in agents])
    speeds = jax.vmap(partial(target_speeds, fc=cfg.feedback))(geoms, v0=v0)
    prepared = [
        prepare_feedback_step(
            a.x0,
            a.U_nom,
            a.path_window,
            a.dist_acc,
            a.grid_index,
            a.grid_index_prev,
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
            speed=speed,
        )
        for a, speed in zip(agents, speeds)
    ]
    samples = [
        fn(key=keys[k], U_nom=fs.U_nom, sigma=fs.sigma_steps)
        for k, (fn, fs) in enumerate(zip(sample_fns, prepared))
    ]
    rollouts = joint_feedback_rollouts(
        [a.x0 for a in agents],
        samples,
        [fs.model for fs in prepared],
        [fs.sub for fs in prepared],
        unroll=unroll,
    )

    costs = []
    for a, fs, r_all, other in zip(agents, prepared, rollouts, others):
        other_pos = plan_at(other, fs.ct.t)
        other_s = progress_on_path(fs.model.path.geom, other_pos)

        def cost_fn(
            r: object,
            a: AgentData = a,
            fs: object = fs,
            other_pos: Array = other_pos,
            other_s: Array = other_s,
            valid: Array = other.valid,
        ) -> Array:
            pos, s, dist_sq = fs.checked(r)
            racing = tracked_cost(
                pos,
                r.U,
                s,
                dist_sq,
                u_prev=a.u_prev,
                gates=a.gates,
                target_gates=a.target_gates,
                obstacles_pos=a.obstacles_pos,
                obstacles_inflation=a.obstacles_inflation,
                sigma=sigma,
                cc=cfg.costs,
                cg=cg,
                ct=fs.ct,
                dt_control=dt,
            )
            return racing + interaction_cost(
                pos, s, other_pos, other_s, valid, fs.ct, dt, cfg.costs, cfg.multi_agent
            )

        costs.append(jax.vmap(cost_fn)(r_all))

    updates = weighted_averages(rollouts, costs, [r.offsets for r in rollouts], target_ess)
    results = []
    for a, fs, r_all, (U_new, info) in zip(agents, prepared, rollouts, updates):
        m = fs.model
        action = first_action(
            a.x0,
            U_new[0],
            path=m.path,
            lo=lo,
            hi=hi,
            params=params,
            fc=m.fc,
            dist_acc=m.dist_acc,
            n_lookahead=m.n_lookahead,
        )
        plan = mean_plan(r_all.X, info.weights, fs.sub.dts)
        # The next step is dt later
        plan = plan._replace(t=plan.t - dt)
        results.append(AgentResult(U_new, action, plan, info.ess, info.lam))
    return tuple(results)


class MultiAgentMPPI(AttitudeMPPI):
    """`AttitudeMPPI` that plans against the other drone of a two-drone race."""

    def __init__(self, obs: dict[str, NDArray[np.floating]], info: dict, config: dict):
        """Initialize the controller.

        Args:
            obs: The initial observation of all drones (leading drone axis), or of one drone.
            info: Additional environment information; `info["rank"]` is the own drone's index.
            config: The race configuration.
        """
        self._multi_obs = np.ndim(obs["pos"]) == 2
        self._rank = int(info.get("rank", 0)) if self._multi_obs else 0
        self._joint = None  # the joint step, None while flying as the single-agent MPPI
        super().__init__(self._own(obs), info, config)

        mc = self._mc = self._cfg.multi_agent
        if not (mc.enabled and self._multi_obs):
            return
        if not self._feedback:
            raise ValueError("multi_agent needs sampling = 'feedback'")
        n_drones = np.shape(obs["pos"])[0]
        if n_drones != 2:
            raise ValueError(f"multi_agent plans against one other drone, got {n_drones} drones")
        self._other = 1 - self._rank
        self._simulate_opponent = mc.opponent_samples > 0

        kw = dict(self._feedback_kwargs)
        n_states = sum(kw["n_rollout_sub"]) + 1
        # Times of the constant-velocity plans, as many as a predicted plan has
        self._cv_times = np.linspace(0.0, self._lengths[-1], n_states).astype(np.float32)
        sample_fns = [self._sample_fn]
        if self._simulate_opponent:
            sample_fns.append(
                partial(
                    feedback_samples,
                    n_samples=mc.opponent_samples,
                    U_hover=self._U_hover,
                    n_near=self._cfg.grid.n_fine,
                    near_fraction=self._cfg.near_fraction,
                )
            )
            pl = self._cfg.planner
            self._opp_tracker = PathTracker(
                SplinePlanner(self._own(obs, self._other), config),
                window_speed=pl.progress_max_speed,
                window_behind=pl.progress_behind,
                window_ahead=pl.progress_ahead,
                window_ds=pl.progress_ds,
            )
        step_fn = partial(multi_agent_step, sample_fns=tuple(sample_fns), **kw)
        self._joint = jax.jit(step_fn, compiler_options=_compiler_options())
        self._reset_opponent()

        # Warm-up call so the jit compilation happens here and not in the first control step
        self._all_obs = obs
        if self._opponent_in_race(obs):
            jax.block_until_ready(self._run_joint(self._key, self._own(obs), commit=False))

    # --- the multi-drone interface ---

    def compute_control(self, obs: ObservationDict, info: dict | None = None) -> NDArray:
        """The command of the own drone, from the observation of all drones."""
        self._all_obs = obs
        return super().compute_control(self._own(obs), info)

    @property
    def finished(self) -> bool:
        """Whether the controller reached the end of its path."""
        return self._finished

    def episode_callback(self):
        """Reset the internal state."""
        super().episode_callback()
        if self._joint is not None:
            self._reset_opponent()

    # --- internals ---

    def _own(self, obs: dict, index: int | None = None) -> dict:
        """One drone's part of the observation, the own drone's by default."""
        if not self._multi_obs:
            return obs
        index = self._rank if index is None else index
        return {k: v[index] for k, v in obs.items()}

    def _opponent_in_race(self, obs: dict) -> bool:
        return float(obs["pos"][self._other][2]) > OUT_OF_RACE_Z

    def _reset_opponent(self):
        self._opp_U = jnp.zeros_like(self._U_hover)
        self._opp_u_prev = self._U_hover[0]
        self._opp_thrust = 0.0
        self._opp_grid_prev = None
        self._plan_for_ego = None  # the opponent's predicted plan of the last step
        self._plan_for_opp = None  # the ego's predicted plan of the last step

    def _run_step(self, key: Array, obs: ObservationDict) -> tuple[Array, Array, StepInfo]:
        """The joint step while the opponent is in the race, else the single-agent step."""
        if self._joint is None or not self._opponent_in_race(self._all_obs):
            return super()._run_step(key, obs)
        return self._run_joint(key, obs)

    def _cv_plan(self, obs: dict) -> OtherPlan:
        pos, vel = (np.asarray(obs[k], dtype=np.float32) for k in ("pos", "vel"))
        return constant_velocity_plan(pos, vel, self._cv_times, np.float32(1.0))

    def _agent_data(
        self, obs: dict, thrust: float, tracker: PathTracker, **kw: object
    ) -> AgentData:
        """A drone's per-step data, as numpy arrays: they reach the device in one transfer."""
        return AgentData(
            x0=self._state_np(obs, thrust),
            gates=self._gates_np(obs),
            target_gates=self._target_gates_np(obs),
            path_window=tracker.path_window().astype(np.float32),
            obstacles_pos=np.asarray(obs["obstacles_pos"], dtype=np.float32),
            obstacles_inflation=np.where(
                obs["obstacles_visited"], 0.0, self._obstacle_uncertainty
            ).astype(np.float32),
            **kw,
        )

    def _run_joint(
        self, key: Array, obs: ObservationDict, commit: bool = True
    ) -> tuple[Array, Array, StepInfo]:
        """Plan the ego and, if simulated, the opponent in one call.

        Args:
            key: PRNG key of this step.
            obs: The own drone's observation.
            commit: Whether to keep the opponent's new state (False for the warm-up call).
        """
        opp_obs = self._own(self._all_obs, self._other)
        ego = self._agent_data(
            obs,
            self._thrust,
            self._tracker,
            U_nom=self._U_nom,
            u_prev=self._u_prev,
            dist_acc=self._dist,
            grid_index=self._grid_index,
            grid_index_prev=self._grid_index_prev,
        )
        if not self._simulate_opponent:
            (res,) = self._joint(key, (ego,), (self._cv_plan(opp_obs),))
            return res.U_new, res.action, StepInfo(ess=res.ess, lam=res.lam, preview=None)

        self._opp_tracker.update(opp_obs, self._cfg.horizon, self._dt, self._path_reach_m)
        grid = self._horizon_index(self._opp_tracker, int(opp_obs["n_gates_passed"]))
        grid_prev = grid if self._opp_grid_prev is None else self._opp_grid_prev
        opp = self._agent_data(
            opp_obs,
            self._opp_thrust,
            self._opp_tracker,
            U_nom=self._opp_U,
            u_prev=self._opp_u_prev,
            dist_acc=np.zeros(3, dtype=np.float32),
            grid_index=grid,
            grid_index_prev=grid_prev,
        )
        plan_ego = self._plan_for_ego or self._cv_plan(opp_obs)
        plan_opp = self._plan_for_opp or self._cv_plan(obs)
        if not self._mc.opponent_avoids:
            plan_opp = plan_opp._replace(valid=np.float32(0.0))
        res_ego, res_opp = self._joint(key, (ego, opp), (plan_ego, plan_opp))
        if commit:
            self._opp_U = res_opp.U_new
            self._opp_u_prev = res_opp.action
            # The opponent's thrust is not observed either: its predicted commands pass the lag
            thrust_cmd = float(np.asarray(res_opp.action)[3])
            self._opp_thrust += self._thrust_gain * (thrust_cmd - self._opp_thrust)
            self._opp_grid_prev = grid
            self._plan_for_ego = res_opp.plan
            self._plan_for_opp = res_ego.plan
        return (
            res_ego.U_new,
            res_ego.action,
            StepInfo(ess=res_ego.ess, lam=res_ego.lam, preview=None),
        )
