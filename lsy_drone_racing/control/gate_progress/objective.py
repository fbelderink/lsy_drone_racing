"""MPCC++ objective with a dense gate progress reward.

The cost is the MPCC++ cost (`mpcc/cost_pp.py`) minus w_gate_progress times the accumulated gate
progress G (`gate_progress/progress.py`) summed over all states of a rollout. Summing over the
states rewards reaching more progress earlier. The sparse gate pass reward of MPCC++
(`w_gate_pass`) is turned off, since G already earns the full +1 at every pass.

Scaling the lag and contour weights down (`tracking_scale`) leaves the gate progress as the main
reward, while the tunnel around the centerline still keeps the drone clear of the gate frames.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING, Any

import jax.numpy as jnp
import numpy as np
from scipy.spatial.transform import Rotation as R

from lsy_drone_racing.control.gate_progress.progress import (
    accumulated_gate_progress,
    segment_starts,
)
from lsy_drone_racing.control.gate_progress.shape import SHAPES
from lsy_drone_racing.control.mpcc.cost_pp import CorridorObjective, MPCCPPParams, mpcc_pp_cost
from lsy_drone_racing.control.mpcc.mppi_mpcc import next_gates

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from crazyflow import Sim
    from jax import Array
    from numpy.typing import NDArray

    from lsy_drone_racing.control.mpcc.cost import ProgressLimits
    from lsy_drone_racing.control.mpcc.path import ArcLengthPath
    from lsy_drone_racing.control.planner.centerline import CenterlinePlanner

W_GATE_PROGRESS = 100.0  # Reward per unit of gate progress and state
SHAPE_A = 3.0  # Sharpness of the Cauchy shape, h = 0.1 at the previous gate
SHAPE_B = 2.0  # Sharpness of the Gaussian shape, h = 0.02 at the previous gate
# Factor on the lag and contour weights of the controllers that mainly follow the gate progress
BARE_TRACKING_SCALE = 0.1
TRACKING_WEIGHTS = ("q_lag", "q_contour_h", "q_contour_v")
# Defaults of the controllers on the full MPCC++ cost: a gate progress weight small enough that
# the MPCC++ terms lead
PP_OVERRIDES = {"w_gate_progress": 30.0}


@dataclass(frozen=True)
class GateProgressParams:
    """Parameters of the gate progress controllers.

    Attributes:
        pp: MPCC++ parameters, with the tracking weights already scaled and `w_gate_pass` = 0.
        shape: Name of the shape function, a key of `shape.SHAPES`.
        tracking_scale: Factor applied to the lag and contour weights of pp.
        shape_a: Sharpness of the Cauchy shape.
        shape_b: Sharpness of the Gaussian shape.
        w_gate_progress: Reward per unit of gate progress and state.
    """

    pp: MPCCPPParams
    shape: str
    tracking_scale: float
    shape_a: float = SHAPE_A
    shape_b: float = SHAPE_B
    w_gate_progress: float = W_GATE_PROGRESS

    @classmethod
    def from_overrides(
        cls, overrides: Mapping[str, Any], shape: str, tracking_scale: float
    ) -> GateProgressParams:
        """The default parameters with some of them replaced.

        Args:
            overrides: New values by name: "shape_a", "shape_b", "w_gate_progress",
                "tracking_scale" and any name of `MPCCPPParams.from_overrides`. Overridden lag and
                contour weights are scaled too.
            shape: Name of the shape function, a key of `shape.SHAPES`.
            tracking_scale: Factor on the lag and contour weights, unless overridden.

        Returns:
            The parameters.

        Raises:
            KeyError: If the shape or a parameter name is unknown.
        """
        if shape not in SHAPES:
            raise KeyError(f"Unknown gate progress shape: {shape}")
        own = {}
        pp_overrides = {}
        for name, value in overrides.items():
            if name in ("shape_a", "shape_b", "w_gate_progress"):
                own[name] = float(value)
            elif name == "tracking_scale":
                tracking_scale = float(value)
            else:
                pp_overrides[name] = value
        pp = MPCCPPParams.from_overrides(pp_overrides)
        weights = dict(pp.weights)
        for name in TRACKING_WEIGHTS:
            weights[name] = weights[name] * tracking_scale
        collision_weights = pp.collision_weights | {"w_gate_pass": 0.0}
        pp = replace(pp, weights=weights, collision_weights=collision_weights)
        return cls(pp, shape, tracking_scale, **own)

    @property
    def shape_param(self) -> float:
        """Parameter of the chosen shape function (unused by the parameter-free shapes)."""
        return {"cauchy": self.shape_a, "gauss": self.shape_b}.get(self.shape, 0.0)


def gate_progress_cost(
    X: Array,
    U: Array,
    u_prev: Array,
    theta: Array,
    v_theta: Array,
    dv_theta: Array,
    path: ArcLengthPath,
    cost_inputs: dict,
    shape_fn: Callable[[Array, float], Array],
) -> Array:
    """Compute the MPCC++ cost minus the gate progress reward of a single rollout.

    Args:
        X: State trajectory with shape (H + 1, 13), held at the first crashed state.
        U: Control sequence with shape (H, 4).
        u_prev: Previous control input with shape (4,).
        theta: Progress trajectory with shape (H + 1,).
        v_theta: Progress speed trajectory with shape (H + 1,).
        dv_theta: Progress acceleration sequence with shape (H,).
        path: The path to follow.
        cost_inputs: The inputs of `mpcc_pp_cost`, plus "next_gates", "next_gates_active",
            "segment_starts" (see `accumulated_gate_progress`), "w_gate_progress" and
            "shape_param".
        shape_fn: Shape function h, see `gate_progress/shape.py`.

    Returns:
        The scalar cost.
    """
    corridor_cost = mpcc_pp_cost(X, U, u_prev, theta, v_theta, dv_theta, path, cost_inputs)
    progress = accumulated_gate_progress(
        X[:, :3],
        cost_inputs["next_gates"],
        cost_inputs["next_gates_active"],
        cost_inputs["segment_starts"],
        shape_fn,
        cost_inputs["shape_param"],
    )
    return corridor_cost - cost_inputs["w_gate_progress"] * jnp.sum(progress)


class GateProgressObjective:
    """Objective for `MPPIMPCC`: the MPCC++ objective plus the dense gate progress reward.

    Delegates the tunnel, the speed profile and the progress limits to a `CorridorObjective`.
    """

    def __init__(
        self,
        obs: dict[str, NDArray[np.floating]],
        config: dict,
        planner: CenterlinePlanner,
        params: GateProgressParams,
    ):
        """Initialize the objective.

        Args:
            obs: The initial observation, whose position starts the segment to the first gate.
            config: The race configuration.
            planner: Planner of the centerline, which provides the gate crossings.
            params: Parameters of the gate progress and the MPCC++ cost.
        """
        self._corridor = CorridorObjective(config, planner, params.pp)
        self._params = params
        self._start_pos = np.asarray(obs["pos"], dtype=np.float32)
        # Created once, so the jitted MPPI update sees the same static cost function
        self.cost_fn = partial(gate_progress_cost, shape_fn=SHAPES[params.shape])

    @property
    def limits(self) -> ProgressLimits:
        """Limits of the progress states, those of MPCC++."""
        return self._corridor.limits

    @property
    def speed_limit(self) -> Array:
        """Speed profile of the current path, see `CorridorObjective.on_new_path`."""
        return self._corridor.speed_limit

    def on_new_path(self, path: ArcLengthPath):
        """Compute the tunnel and the speed profile on the new path."""
        self._corridor.on_new_path(path)

    def cost_inputs(self, obs: dict[str, NDArray[np.floating]]) -> dict:
        """The MPCC++ inputs plus the next gates, their segment starts and the reward."""
        gates_normal = R.from_quat(obs["gates_quat"]).apply([1, 0, 0])
        gates, active = next_gates(obs, gates_normal)
        starts = segment_starts(obs, self._start_pos, np.asarray(gates[:, :3]))
        return self._corridor.cost_inputs(obs) | {
            "next_gates": gates,
            "next_gates_active": active,
            "segment_starts": jnp.asarray(starts, dtype=jnp.float32),
            "w_gate_progress": self._params.w_gate_progress,
            "shape_param": self._params.shape_param,
        }

    def max_progress(self, obs: dict[str, NDArray[np.floating]]) -> float:
        """Bound on the measured progress, that of MPCC++."""
        return self._corridor.max_progress(obs)

    def render(self, sim: Sim):
        """Nothing to draw beyond the path."""
        self._corridor.render(sim)
