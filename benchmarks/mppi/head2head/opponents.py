"""Controllers of the two-drone benchmark, chosen by name (`RACERS`).

Every racer follows the multi-drone convention of `scripts/multi_sim.py`: it gets the observation
of all drones, with a leading drone axis, and its own index in `info["rank"]`. The racers here are
blind to the other drone: `Blind` hands a single-drone controller only its own entries. A
controller that reacts to the opponent is added as another entry of `RACERS` without the wrapper.

- `mppi`: the current single-agent default of `AttitudeMPPI`.
- `pd`: the tracking controller of the MPPI's feedback sampling on its own, along the same path.
- `rl`: the PPO checkpoint of `attitude_rl.py`, fed samples of the same path.
- `ma` and its variants (`variants.py`): `MultiAgentMPPI`, which plans against the other drone.

`pd` and `rl` plan their path with the MPPI's planner, so they replan when gates and obstacles are
revealed, as the MPPI does. Unlike the MPPI, they do not avoid obstacles themselves, so their
planner keeps more distance to the poles and may push the path in more places (`follower_planner`).
"""

from __future__ import annotations

import copy
import sys
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Callable

import jax
import jax.numpy as jnp
import numpy as np
from crazyflow.dynamics import Dynamics, load_params
from scipy.spatial.transform import Rotation as R

from lsy_drone_racing.control.attitude_mppi import AttitudeMPPI
from lsy_drone_racing.control.attitude_rl import AttitudeRL
from lsy_drone_racing.control.mid_level.path_tracker import PathTracker
from lsy_drone_racing.control.mppi.config import load_mppi_config
from lsy_drone_racing.control.mppi.cost import path_geometry
from lsy_drone_racing.control.mppi.dynamics import action_limits
from lsy_drone_racing.control.mppi.feedback import (
    TrackingPath,
    pursuit_reference,
    target_speeds,
    tracking_action,
)
from lsy_drone_racing.control.multi_agent_mppi import MultiAgentMPPI
from lsy_drone_racing.control.planner.high_level_planner import SplinePlanner

sys.path.insert(0, str(Path(__file__).parent))
from variants import MULTI_AGENT_VARIANTS  # noqa: E402

if TYPE_CHECKING:
    from numpy.typing import NDArray

# Parameters of the `pd` racer that differ from the MPPI's tracking controller (`[feedback]`).
# With the MPPI's values it crashes early: it has no sampled offsets to correct its corner cutting.
# These finish 8/8 solo flights on `real_track` (seeds 101-108) in 34 s
PD_FEEDBACK = {
    "v_max": 2.0,
    "lookahead": 0.25,
    "a_lat_max": 5.0,
    "kp": [18.0, 18.0, 36.0],
    "kd": [7.0, 7.0, 10.5],
}
# The `rl` racer's reference: this speed in m/s along the path, starting this far in meters ahead
# of the drone's progress. 8/8 solo flights on the same seeds in 53 s; at 0.85 m/s at most 4/8
RL_SPEED = 0.75
RL_LEAD = 0.1
# Distance in meters that the path of `pd` and `rl` keeps to the obstacles, on top of the planner's
OBSTACLE_CLEARANCE = 0.15
# Places per pass at which their planner may push the path. Its default of 8 does not cover the
# three laps of `real_track`
MAX_PUSHES = 32


def follower_planner(obs: dict, config: dict, clearance: float) -> SplinePlanner:
    """The MPPI's planner, set up for a controller that only follows the path."""
    planner = SplinePlanner(obs, config)
    strategy = planner._ca_strat
    avoid_obstacles = strategy.avoid_obstacle_collision
    avoid_gates = strategy.avoid_gate_collision
    gate_clearance = strategy._clearance

    def obstacles(obs: dict, ref: object) -> object:
        strategy._clearance = gate_clearance + clearance
        try:
            return avoid_obstacles(obs, ref, max_pushes=MAX_PUSHES)
        finally:
            strategy._clearance = gate_clearance

    strategy.avoid_obstacle_collision = obstacles
    strategy.avoid_gate_collision = partial(avoid_gates, max_pushes=MAX_PUSHES)
    return planner


class PDRacer:
    """Follows the planner's path with the PD tracking controller of `mppi/feedback.py`."""

    def __init__(
        self,
        obs: dict,
        info: dict,
        config: dict,
        feedback: dict | None = None,
        clearance: float = OBSTACLE_CLEARANCE,
    ):
        """Build the path from the initial observation and compile the controller."""
        cfg = load_mppi_config(overrides={"feedback": PD_FEEDBACK | (feedback or {})})
        params = load_params(Dynamics.so_rpy_rotor_drag, config.sim.drone)
        lo, hi = action_limits(params)
        self._dt = 1.0 / config.env.freq
        self._tracker = PathTracker(
            follower_planner(obs, config, clearance),
            window_speed=cfg.planner.progress_max_speed,
            window_behind=cfg.planner.progress_behind,
            window_ahead=cfg.planner.progress_ahead,
            window_ds=cfg.planner.progress_ds,
        )
        n_lookahead = int(round(cfg.feedback.lookahead / cfg.planner.progress_ds))

        def act(x: jax.Array, window: jax.Array) -> jax.Array:
            geom = path_geometry(window)
            path = TrackingPath(geom=geom, speed=target_speeds(geom, cfg.feedback))
            p_ref, v_ref, tangent = pursuit_reference(path, geom.start, n_lookahead)
            u = tracking_action(x, p_ref, v_ref, tangent, cfg.feedback, params, jnp.zeros(3))
            return jnp.clip(u, lo, hi)

        self._act = jax.jit(act)
        self.finished = False
        self.compute_control(obs)  # compile before the race starts

    def compute_control(self, obs: dict, info: dict | None = None) -> NDArray:
        """The command [roll, pitch, yaw, thrust]."""
        self._tracker.update(obs, 30, self._dt)
        self.finished = self._tracker.progress >= self._tracker.reference.length
        # [pos, rpy, vel]; the tracking controller does not use the rates and the thrust state
        rpy = R.from_quat(obs["quat"]).as_euler("xyz")
        x = np.concatenate((obs["pos"], rpy, obs["vel"], np.zeros(4)))
        window = jnp.asarray(self._tracker.path_window(), dtype=jnp.float32)
        return np.asarray(self._act(jnp.asarray(x, dtype=jnp.float32), window), dtype=np.float32)


class RLRacer(AttitudeRL):
    """The PPO policy of `AttitudeRL`, following the planner's path instead of its waypoints.

    The policy was trained to follow a trajectory given as 10 points, 0.1 s apart. Here the points
    lie on the planner's path at `speed`, starting `lead` meters ahead of the drone's progress, so
    that the reference waits for the drone instead of running ahead in time.
    """

    def __init__(
        self,
        obs: dict,
        info: dict,
        config: dict,
        speed: float = RL_SPEED,
        lead: float = RL_LEAD,
        clearance: float = OBSTACLE_CLEARANCE,
    ):
        """Load the policy and build the path from the initial observation."""
        super().__init__(obs, info, config)
        self._speed, self._lead = speed, lead
        self._tracker = PathTracker(follower_planner(obs, config, clearance))
        self.finished = False

    def compute_control(self, obs: dict, info: dict | None = None) -> NDArray:
        """The command [roll, pitch, yaw, thrust]."""
        self._tracker.update(obs, 30, 1.0 / self.freq)
        ref = self._tracker.reference
        self.finished = self._tracker.progress >= ref.length
        # One point per control step over the policy's preview; `_tick` stays 0
        t = np.arange(self.sample_offsets[-1] + 2) / self.freq
        self.trajectory = ref(self._tracker.progress + self._lead + self._speed * t)
        return super().compute_control(obs, info)


class MPPIRacer(AttitudeMPPI):
    """`AttitudeMPPI` with the `finished` attribute of the other racers."""

    @property
    def finished(self) -> bool:
        """Whether the controller reached the end of its path."""
        return self._finished


class Blind:
    """Hands a single-drone controller its own part of the multi-drone observation."""

    def __init__(self, cls: type, obs: dict, info: dict, config: dict):
        """Build the controller from its own part of the observation."""
        self._rank = info["rank"]
        self.controller = cls(self._own(obs), info, config)

    def _own(self, obs: dict) -> dict:
        return {k: v[self._rank] for k, v in obs.items()}

    def compute_control(self, obs: dict, info: dict) -> NDArray:
        """The command of the wrapped controller."""
        return self.controller.compute_control(self._own(obs), info)

    @property
    def finished(self) -> bool:
        """Whether the controller reached the end of its path."""
        return self.controller.finished


def multi_agent_racer(params: dict) -> Callable:
    """Factory of a `MultiAgentMPPI` with these `multi_agent` parameters (enabled)."""

    def make(obs: dict, info: dict, config: dict) -> MultiAgentMPPI:
        config = copy.deepcopy(config)
        mppi = dict(config.controller.get("mppi", {}))
        mppi["multi_agent"] = {"enabled": True, **params}
        config.controller.mppi = mppi
        return MultiAgentMPPI(obs, info, config)

    return make


# name -> factory(obs of all drones, info with "rank", race config)
RACERS: dict[str, Callable] = {
    "mppi": lambda obs, info, config: Blind(MPPIRacer, obs, info, config),
    "pd": lambda obs, info, config: Blind(PDRacer, obs, info, config),
    "rl": lambda obs, info, config: Blind(RLRacer, obs, info, config),
    # the multi-agent MPPI, plans against the other drone; variants in `variants.py`
    **{name: multi_agent_racer(params) for name, params in MULTI_AGENT_VARIANTS.items()},
}
