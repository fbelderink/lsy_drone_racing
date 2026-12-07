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
from typing import TYPE_CHECKING

import jax.numpy as jnp
import numpy as np
from scipy.spatial.transform import Rotation as R

from lsy_drone_racing.control.gate_progress.progress import (
    accumulated_gate_progress,
    segment_starts,
)
from lsy_drone_racing.control.gate_progress.shape import SHAPES
from lsy_drone_racing.control.mpcc.config import MPCCPPParams
from lsy_drone_racing.control.mpcc.cost_pp import CorridorObjective, mpcc_pp_cost
from lsy_drone_racing.control.mpcc.mppi_mpcc import next_gates

if TYPE_CHECKING:
    from collections.abc import Callable

    from crazyflow import Sim
    from jax import Array
    from numpy.typing import NDArray

    from lsy_drone_racing.control.mpcc.cost import ProgressLimits
    from lsy_drone_racing.control.mpcc.path import ArcLengthPath
    from lsy_drone_racing.control.planner.centerline import CenterlinePlanner


@dataclass
class GateProgressParams(MPCCPPParams):
    """Parameters of the gate progress controllers: those of MPCC++ and of the gate progress.

    The sparse gate pass reward `collision.w_gate_pass` is meant to be 0, since the gate progress
    already earns the full +1 at every pass.

    Attributes:
        shape: Name of the shape function, a key of `shape.SHAPES`.
        w_gate_progress: Reward per unit of gate progress and state.
        tracking_scale: Factor on the lag and contour weights (`weights.q_lag`,
            `weights.q_contour_h`, `weights.q_contour_v`).
    """

    shape: str
    w_gate_progress: float
    tracking_scale: float

    def scaled_tracking(self) -> GateProgressParams:
        """The parameters with the lag and contour weights multiplied by tracking_scale."""
        weights = self.weights
        scaled = replace(
            weights,
            q_lag=weights.q_lag * self.tracking_scale,
            q_contour_h=weights.q_contour_h * self.tracking_scale,
            q_contour_v=weights.q_contour_v * self.tracking_scale,
        )
        return replace(self, weights=scaled)


def gate_progress_cost(
    X: Array,
    U: Array,
    u_prev: Array,
    theta: Array,
    v_theta: Array,
    dv_theta: Array,
    path: ArcLengthPath,
    cost_inputs: dict,
    shape_fn: Callable[[Array], Array],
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
            "segment_starts" (see `accumulated_gate_progress`) and "w_gate_progress".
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
            params: Parameters of the gate progress and the MPCC++ cost, with the lag and contour
                weights not yet scaled by tracking_scale.

        Raises:
            KeyError: If the shape is unknown.
        """
        if params.shape not in SHAPES:
            raise KeyError(f"Unknown gate progress shape: {params.shape}")
        self._corridor = CorridorObjective(config, planner, params.scaled_tracking())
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
        }

    def max_progress(self, obs: dict[str, NDArray[np.floating]]) -> float:
        """Bound on the measured progress, that of MPCC++."""
        return self._corridor.max_progress(obs)

    def render(self, sim: Sim, progress: float):
        """Draw what MPCC++ draws: its tunnel ahead of the drone."""
        self._corridor.render(sim, progress)
