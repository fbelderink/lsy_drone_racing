"""MPCC++ cost, after Krinner, Romero et al., "MPCC++", RSS 2024 (Eq. 6, 7 and 14).

Compared to the MPCC cost of `mpcc/cost.py`, the contour weight is constant and low, and safety at
the gates comes from a soft tunnel constraint instead (see `mpcc/corridor.py`). The contour error
is split into its horizontal and vertical components along the tunnel's axes. The quadratic cost
R_v * v^2 against the reward mu * v makes mu / (2 R_v) the preferred progress speed. R_v rises where
the path approaches a gate whose true pose is not revealed yet, so the drone slows down until it
sees the gate, similar to how the contour weight of `mpcc/cost.py` rises at the gates. Unlike in the
paper, the progress speed is also capped by the centerline's curvature
(`mppi_mpcc.path_speed_profile`): without that, the drone enters tight turns, e.g. between two
stacked gates, too fast and overshoots them.

The inputs follow the conventions of `mpcc/cost.py`: command differences replace the single rotor
thrust differences, and rpy rates replace the body rates.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np

from lsy_drone_racing.control.mpcc.config import weights_dict
from lsy_drone_racing.control.mpcc.corridor import (
    drawn_tunnel_end,
    tunnel_barrier,
    tunnel_frame,
    tunnel_half_width_profile,
    tunnel_panels,
)
from lsy_drone_racing.control.mpcc.cost import ProgressLimits, contouring_errors
from lsy_drone_racing.control.mpcc.mppi_mpcc import path_speed_profile
from lsy_drone_racing.control.mpcc.path import path_lookup, profile_lookup
from lsy_drone_racing.control.mppi.visualization import draw_boxes
from lsy_drone_racing.control.utils.collision import GATE_INNER_HALF_WIDTH
from lsy_drone_racing.control.utils.utils import drone_collision_radius

if TYPE_CHECKING:
    from crazyflow import Sim
    from jax import Array
    from numpy.typing import NDArray

    from lsy_drone_racing.control.mpcc.config import MPCCPPParams
    from lsy_drone_racing.control.mpcc.path import ArcLengthPath
    from lsy_drone_racing.control.planner.centerline import CenterlinePlanner

# Tunnel shape, see `corridor.tunnel_half_width_profile`
# Clearance in meters to the gate opening's edge, beyond the drone's collision sphere. The corners
# of its collision box reach 1.3 cm beyond the sphere, which the rollouts' gate contact check covers
# with its own margin (`attitude_mppi_mpcc_pp.GATE_MARGIN`).
TUNNEL_MARGIN = 0.001
# The half-width is within 1 % of its value at the gate up to 0.1 m from the gate, which covers the
# drone's radius plus the frame's depth, and back to nominal about 0.6 m from the gate
TUNNEL_D_MID = 0.35
TUNNEL_STEEPNESS = 0.05

# Progress speed limit on straight parts of the centerline in m/s, far above what the drone reaches
V_STRAIGHT_MAX = 100.0

# How far in meters past the next gate's crossing the measured progress may be, since the
# environment counts a gate as passed only after the step in which the drone crossed it
GATE_PASS_MARGIN = 0.1

# How far in meters beyond the sensor range around an unrevealed gate the drone already slows down
PANEL_LENGTH = 0.25  # Length in meters of the boxes that draw the tunnel's walls along the path
TUNNEL_RGBA = (0.35, 0.4, 0.95, 0.12)  # Transparent blue of the drawn tunnel
N_DRAWN_GATES = 2  # The tunnel is drawn from the drone up to the gate after the next gate
SLOW_MARGIN = 0.3


def progress_speed_weight(
    path_pos: Array, gates_pos: Array, gates_revealed: Array, slow_radius: float, weights: dict
) -> Array:
    """Weight of the squared progress speed, which rises near gates whose pose is not revealed.

    The weight depends on the path position, not on the drone position. It rises along a sigmoid of
    the horizontal distance to every unrevealed gate, which is halfway up at slow_radius, the same
    horizontal distance at which the sensors reveal the poses.

    Args:
        path_pos: Path positions with shape (..., 3).
        gates_pos: Gate positions with shape (n_gates, 3).
        gates_revealed: Whether each gate's true pose is known, with shape (n_gates,).
        slow_radius: Horizontal distance in meters from a gate at which the slowdown is halfway.
        weights: Cost weights by name, see `mpcc/config.MPCCPPWeights`.

    Returns:
        The weights with shape (...,).
    """
    distance = jnp.linalg.norm(path_pos[..., None, :2] - gates_pos[:, :2], axis=-1)
    near = jax.nn.sigmoid((slow_radius - distance) / weights["slow_sigma"])
    n_near_unrevealed = jnp.sum(near * ~gates_revealed, axis=-1)
    return weights["r_v_theta"] + weights["r_v_theta_unrevealed"] * n_near_unrevealed


def mpcc_pp_cost(
    X: Array,
    U: Array,
    u_prev: Array,
    theta: Array,
    v_theta: Array,
    dv_theta: Array,
    path: ArcLengthPath,
    cost_inputs: dict,
) -> Array:
    """Compute the MPCC++ cost of a single rollout.

    Args:
        X: State trajectory with shape (H + 1, 13).
        U: Control sequence with shape (H, 4).
        u_prev: Previous control input with shape (4,).
        theta: Progress trajectory with shape (H + 1,).
        v_theta: Progress speed trajectory with shape (H + 1,).
        dv_theta: Progress acceleration sequence with shape (H,). Not penalised.
        path: The path to follow.
        cost_inputs: "weights" (see `mpcc/config.MPCCPPWeights`), "half_width", the tunnel's
            half-width on the path's grid with shape (N,), and for the slowdown near unrevealed
            gates (see `progress_speed_weight`) "gates_pos", "gates_revealed" and "slow_radius".

    Returns:
        The scalar cost.
    """
    weights = cost_inputs["weights"]
    path_pos, tangent = path_lookup(path, theta)
    contour, lag = contouring_errors(X[:, :3], path_pos, tangent)
    n, b = tunnel_frame(tangent)
    # The contour error is normal to the tangent, so it is e_n * n + e_b * b
    e_n = jnp.sum(contour * n, axis=-1)
    e_b = jnp.sum(contour * b, axis=-1)
    half_width = profile_lookup(cost_inputs["half_width"], path.length, theta)

    horizontal_cost = weights["q_contour_h"] * jnp.sum(e_n**2)
    vertical_cost = weights["q_contour_v"] * jnp.sum(e_b**2)
    lag_cost = weights["q_lag"] * jnp.sum(lag**2)
    roll_pitch_rates_cost = weights["q_rates_rp"] * jnp.sum(X[:, 9:11] ** 2)
    yaw_rate_cost = weights["q_rates_yaw"] * jnp.sum(X[:, 11] ** 2)
    command_change = jnp.diff(jnp.vstack((u_prev, U)), axis=0)
    command_cost = jnp.sum(weights["r_du"] * command_change**2)
    r_v_theta = progress_speed_weight(
        path_pos,
        cost_inputs["gates_pos"],
        cost_inputs["gates_revealed"],
        cost_inputs["slow_radius"],
        weights,
    )
    progress_cost = jnp.sum(r_v_theta * v_theta**2 - weights["mu"] * v_theta)
    tunnel_cost = weights["w_tunnel"] * jnp.sum(
        tunnel_barrier(e_n, e_b, half_width, weights["alpha"])
    )

    return (
        horizontal_cost
        + vertical_cost
        + lag_cost
        + roll_pitch_rates_cost
        + yaw_rate_cost
        + command_cost
        + progress_cost
        + tunnel_cost
    )


class CorridorObjective:
    """MPCC++ objective for `MPPIMPCC`: the cost above with a tunnel around a centerline.

    The tunnel narrows at the gate crossings of `CenterlinePlanner`'s current centerline.
    """

    # The progress never reverses, and may start a step at most 1 m/s faster than the drone moves
    # along the path. Without that bound, the progress can run past a gate's narrow section while
    # the drone is still before the gate, and the drone then flies around the gate. The progress
    # speed has no fixed upper limit, only the speed profile.
    limits = ProgressLimits(v_max=jnp.inf, dv_max=jnp.inf, v_slow=jnp.inf, slack=1.0)

    def __init__(self, config: dict, planner: CenterlinePlanner, params: MPCCPPParams):
        """Initialize the objective.

        Args:
            config: The race configuration.
            planner: Planner of the centerline, which provides the gate crossings.
            params: The controller's parameters: cost weights, tunnel width and speed profile.
        """
        self._params = params
        self._weights = weights_dict(params.weights)
        self._planner = planner
        self._w_gate = (
            GATE_INNER_HALF_WIDTH - drone_collision_radius(config.sim.drone) - TUNNEL_MARGIN
        )
        self._slow_radius = config.env.sensor_range + SLOW_MARGIN
        self._path = None
        self._half_width = None
        self.speed_limit = None
        self._show_corridor = params.visualization.corridor
        self._panels = None  # Boxes that draw the tunnel, see `tunnel_panels`
        self._panel_start = None  # Progress in meters where each segment's boxes start, (M,)
        self._panel_length = 0.0  # Length in meters of the segments along the path

    cost_fn = staticmethod(mpcc_pp_cost)

    def on_new_path(self, path: ArcLengthPath):
        """Compute the tunnel's half-width and the speed profile on the new path's grid."""
        self._path = path
        self._half_width = tunnel_half_width_profile(
            path,
            self._planner.gate_progress,
            self._w_gate,
            self._params.tunnel_w_nominal,
            TUNNEL_D_MID,
            TUNNEL_STEEPNESS,
        )
        self.speed_limit = path_speed_profile(
            path, self._params.a_lat, self._params.a_brake, V_STRAIGHT_MAX
        )
        if self._show_corridor:
            grid_step = float(path.length) / (len(path.positions) - 1)
            stride = max(1, round(PANEL_LENGTH / grid_step))
            self._panels = tunnel_panels(
                np.asarray(path.positions),
                np.asarray(path.tangents),
                np.asarray(self._half_width),
                stride,
            )
            self._panel_length = stride * grid_step
            self._panel_start = np.arange(len(self._panels[0]) // 4) * self._panel_length

    def cost_inputs(self, obs: dict[str, NDArray[np.floating]]) -> dict:
        """The weights, the tunnel's half-width and the gates for the slowdown."""
        return {
            "weights": self._weights,
            "half_width": self._half_width,
            "gates_pos": jnp.asarray(obs["gates_pos"]),
            "gates_revealed": jnp.asarray(obs["gates_visited"]),
            "slow_radius": self._slow_radius,
        }

    def max_progress(self, obs: dict[str, NDArray[np.floating]]) -> float:
        """Progress just past the crossing of the next gate that is not passed yet.

        The drone cannot be further along the path before the environment counts the gate as
        passed. This keeps the measured progress from skipping a gate, e.g. where the path passes
        close to a later section of itself.
        """
        n_passed = int(obs["n_gates_passed"])
        if n_passed >= len(self._planner.gate_progress):
            return float("inf")
        return float(self._planner.gate_progress[n_passed]) + GATE_PASS_MARGIN

    def render(self, sim: Sim, progress: float):
        """Draw the tunnel ahead of the drone as transparent walls, if `visualization.corridor`.

        Only the part from the drone's progress up to the gate after the next gate is drawn.

        Args:
            sim: The simulation whose viewer is drawn into.
            progress: The drone's measured progress along the path in meters.
        """
        if self._panels is None:
            return
        end = drawn_tunnel_end(
            np.asarray(self._planner.gate_progress),
            progress,
            float(self._path.length),
            N_DRAWN_GATES,
        )
        start = self._panel_start
        shown = (start + self._panel_length > progress) & (start < end)
        shown = np.tile(shown, 4)  # The boxes are ordered by wall, then by segment
        draw_boxes(sim, *(a[shown] for a in self._panels), rgba=TUNNEL_RGBA)
