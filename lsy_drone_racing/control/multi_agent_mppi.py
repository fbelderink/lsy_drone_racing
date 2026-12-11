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

With `multi_agent.hypotheses`, the ego does not trust one prediction but is scored against several:
the opponent MPPI's plan, the opponent following its path at its current speed (one more rollout in
the same batch), the opponent MPPI's samples reweighted towards the ego's line (blocking; it costs
no rollouts, but has no warm start of its own) and constant velocity.

The controller follows the multi-drone convention of `scripts/multi_sim.py`: it gets the
observation of all drones with a leading drone axis and its own index in `info["rank"]`. With
`multi_agent.enabled` false, a single-drone observation, or once the opponent is out of the race,
it flies exactly as `AttitudeMPPI`. Only feedback sampling is supported, and two drones.
"""

from __future__ import annotations

from collections import deque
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
    blocking_cost,
    constant_velocity_plan,
    hypotheses_cost,
    hypothesis_weights,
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

HYPOTHESES = ("mppi", "passive", "blocking", "cv")
COMBINE = ("mean", "max", "cvar")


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
    # The opponent's further hypotheses by name ("passive", "blocking"), as `plan`
    extra: dict[str, OtherPlan]


def multi_agent_step(
    key: Array,
    agents: tuple[AgentData, ...],
    others: tuple[OtherPlan | tuple[OtherPlan, ...], ...],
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
    weights: Array | None = None,
) -> tuple[AgentResult, ...]:
    """One feedback MPPI step of several drones in one call, meant to be jitted as a whole.

    Every drone's step is `mppi_step_feedback` with the cost of `interaction_cost` against the
    other drone's plan added, but their rollouts run in one scan.

    Args:
        key: PRNG key of the step, split into one per drone.
        agents: The per-step data of every drone.
        others: For every drone, the other drone's plan to score its rollouts against, with times
            relative to this step. With `cfg.multi_agent.hypotheses`, the ego's entry is a tuple
            with the plan of every hypothesis.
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
        weights: Probabilities (K,) of the ego's hypotheses, equal if None.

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
    mc = cfg.multi_agent
    hypotheses = mc.hypotheses
    simulated = len(agents) > 1
    passive = simulated and "passive" in hypotheses
    blocking = simulated and "blocking" in hypotheses
    rollouts = joint_feedback_rollouts(
        [a.x0 for a in agents],
        samples,
        [fs.model for fs in prepared],
        [fs.sub for fs in prepared],
        unroll=unroll,
        # The opponent keeps its current speed
        passive_speed=jnp.full_like(speeds[1], v0[1]) if passive else None,
    )
    if passive:
        *rollouts, passive_rollout = rollouts

    costs, racing_costs = [], []
    for k, (a, fs, r_all, other) in enumerate(zip(agents, prepared, rollouts, others)):
        several = k == 0 and bool(hypotheses)
        if several:
            other = jax.tree.map(lambda *x: jnp.stack(x), *other)
            other_pos = jax.vmap(plan_at, in_axes=(0, None))(other, fs.ct.t)
            other_s = jax.vmap(progress_on_path, in_axes=(None, 0))(fs.model.path.geom, other_pos)
            valid = other.valid[0]
        else:
            other_pos = plan_at(other, fs.ct.t)
            other_s = progress_on_path(fs.model.path.geom, other_pos)
            valid = other.valid

        def cost_fn(
            r: object,
            a: AgentData = a,
            fs: object = fs,
            other_pos: Array = other_pos,
            other_s: Array = other_s,
            valid: Array = valid,
            interaction: object = (
                partial(hypotheses_cost, weights=weights) if several else interaction_cost
            ),
        ) -> tuple[Array, Array]:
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
            total = racing + interaction(
                pos, s, other_pos, other_s, valid, fs.ct, dt, cfg.costs, mc
            )
            return total, racing

        total, racing = jax.vmap(cost_fn)(r_all)
        costs.append(total)
        racing_costs.append(racing)

    weighted = list(rollouts)
    if blocking:
        # The opponent's samples once more, scored as a drone that races and moves into the ego's
        # line instead of avoiding it
        fs, r_opp = prepared[1], rollouts[1]
        block = jax.vmap(
            lambda r: blocking_cost(fs.checked(r)[0], others[1].pos, fs.ct, dt, cfg.costs, mc)
        )(r_opp)
        costs.append(racing_costs[1] + block)
        weighted.append(r_opp)
    updates = weighted_averages(weighted, costs, [r.offsets for r in weighted], target_ess)

    def next_step_plan(X: Array, weights: Array, sub_dts: Array) -> OtherPlan:
        plan = mean_plan(X, weights, sub_dts)
        # The next step is dt later
        return plan._replace(t=plan.t - dt)

    extra = {}
    if passive:
        extra["passive"] = next_step_plan(passive_rollout.X, jnp.ones(1), prepared[1].sub.dts)
    if blocking:
        extra["blocking"] = next_step_plan(
            rollouts[1].X, updates[2][1].weights, prepared[1].sub.dts
        )

    results = []
    for k, (a, fs, r_all, (U_new, info)) in enumerate(zip(agents, prepared, rollouts, updates)):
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
        plan = next_step_plan(r_all.X, info.weights, fs.sub.dts)
        results.append(
            AgentResult(U_new, action, plan, info.ess, info.lam, extra if k == 1 else {})
        )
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
        if unknown := set(mc.hypotheses) - set(HYPOTHESES):
            raise ValueError(f"Unknown hypotheses {sorted(unknown)}, use {HYPOTHESES}")
        if not self._simulate_opponent and set(mc.hypotheses) - {"cv"}:
            raise ValueError("every hypothesis but 'cv' needs multi_agent.opponent_samples > 0")
        if mc.combine not in COMBINE:
            raise ValueError(f"Unknown multi_agent.combine {mc.combine!r}, use {COMBINE}")
        if not 0 < mc.cvar_alpha <= 1:
            raise ValueError(f"multi_agent.cvar_alpha must be in (0, 1], got {mc.cvar_alpha}")
        if mc.online_weights and mc.online_floor * len(mc.hypotheses) > 1:
            raise ValueError("multi_agent.online_floor must be at most 1 / number of hypotheses")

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
        self._hypothesis_plans = {}  # the opponent's further hypotheses of the last step
        # The hypotheses of the last `online_horizon` seconds and their filtered squared errors
        steps = max(1, round(self._mc.online_horizon / self._dt))
        self._past_plans = deque(maxlen=steps + 1)
        self._error_sq = None

    def _run_step(self, key: Array, obs: ObservationDict) -> tuple[Array, Array, StepInfo]:
        """The joint step while the opponent is in the race, else the single-agent step."""
        if self._joint is None or not self._opponent_in_race(self._all_obs):
            return super()._run_step(key, obs)
        return self._run_joint(key, obs)

    def _cv_plan(self, obs: dict) -> OtherPlan:
        pos, vel = (np.asarray(obs[k], dtype=np.float32) for k in ("pos", "vel"))
        return constant_velocity_plan(pos, vel, self._cv_times, np.float32(1.0))

    def _ego_others(self, opp_obs: dict) -> OtherPlan | tuple[OtherPlan, ...]:
        """What the ego is scored against: the single prediction, or one plan per hypothesis.

        Before the first step there are only constant-velocity guesses.
        """
        cv = self._cv_plan(opp_obs)
        if not self._mc.hypotheses:
            return self._plan_for_ego or cv
        plans = {**self._hypothesis_plans, "cv": cv}
        if self._plan_for_ego is not None:
            plans["mppi"] = self._plan_for_ego
        return tuple(plans.get(name, cv) for name in self._mc.hypotheses)

    def _weights(self, opp_obs: dict, plans: tuple[OtherPlan, ...], commit: bool) -> NDArray | None:
        """Probabilities of this step's hypotheses, None for equal ones.

        Args:
            opp_obs: The other drone's observation.
            plans: The hypotheses the ego plans against in this step.
            commit: Whether to remember them (False for the warm-up call).
        """
        mc = self._mc
        if not mc.hypotheses:
            return None
        k = len(mc.hypotheses)
        weights = np.full(k, 1.0 / k, dtype=np.float32)
        if not (mc.online_weights and commit):
            return weights
        self._past_plans.append(plans)
        if len(self._past_plans) == self._past_plans.maxlen:
            ahead = (self._past_plans.maxlen - 1) * self._dt
            error_sq = np.empty(k)
            for i, plan in enumerate(self._past_plans[0]):
                t, pos = np.asarray(plan.t), np.asarray(plan.pos)
                predicted = np.array([np.interp(ahead, t, pos[:, j]) for j in range(3)])
                error_sq[i] = np.sum((predicted - opp_obs["pos"]) ** 2)
            if self._error_sq is None:
                self._error_sq = error_sq
            else:
                self._error_sq += mc.online_smoothing * (error_sq - self._error_sq)
        if self._error_sq is not None:
            weights = hypothesis_weights(self._error_sq, mc.online_sigma, mc.online_floor)
        return weights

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
            others = self._ego_others(opp_obs)
            weights = self._weights(opp_obs, others, commit)
            (res,) = self._joint(key, (ego,), (others,), weights=weights)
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
        plan_ego = self._ego_others(opp_obs)
        plan_opp = self._plan_for_opp or self._cv_plan(obs)
        if not self._mc.opponent_avoids:
            plan_opp = plan_opp._replace(valid=np.float32(0.0))
        weights = self._weights(opp_obs, plan_ego, commit)
        res_ego, res_opp = self._joint(key, (ego, opp), (plan_ego, plan_opp), weights=weights)
        if commit:
            self._opp_U = res_opp.U_new
            self._opp_u_prev = res_opp.action
            # The opponent's thrust is not observed either: its predicted commands pass the lag
            thrust_cmd = float(np.asarray(res_opp.action)[3])
            self._opp_thrust += self._thrust_gain * (thrust_cmd - self._opp_thrust)
            self._opp_grid_prev = grid
            self._plan_for_ego = res_opp.plan
            self._plan_for_opp = res_ego.plan
            self._hypothesis_plans = res_opp.extra
        return (
            res_ego.U_new,
            res_ego.action,
            StepInfo(ess=res_ego.ess, lam=res_ego.lam, preview=None),
        )
