"""Parameters of the MPPI controller: the schema and the loader.

The dataclasses define which parameters exist, their types, defaults and meaning. The values live
in a TOML file. The loader merges, in this order:

1. the defaults of the dataclasses,
2. the controller's TOML file,
3. overrides, e.g. the `[controller.mppi]` section of a race config or a benchmark's settings.

Unknown keys and values of the wrong type raise an error.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import toml
from omegaconf import OmegaConf

if TYPE_CHECKING:
    from collections.abc import Mapping

CONFIG_DIR = Path(__file__).parents[3] / "config" / "controllers"
DEFAULT_CONFIG_FILE = CONFIG_DIR / "attitude_mppi.toml"


@dataclass
class PlannerConfig:
    """Parameters of the reference path and of how the controller follows it.

    Covers the high-level planner that builds the path through the gates and the
    path tracker that follows the drone's progress along it.
    """

    # Progress is tracked state by state along a rollout, so that it cannot jump to a later part
    # of the path that passes close by: from one state to the next it may advance by at most
    # progress_max_speed * dt and go back by at most progress_back meters
    progress_max_speed: float
    # Window of the reference path in which a rollout's progress is measured, around the drone's
    # progress. Its ends are given in multiples of the reach, the distance a rollout covers at
    # progress_max_speed over the horizon; the window is sampled every progress_ds meters
    progress_behind: float
    progress_ahead: float
    progress_ds: float


@dataclass
class CostConfig:
    """Weights and constants of the racing cost."""

    progress_weight: float  # Reward per meter of progress along the path
    contouring_weight: float  # Weight for the distance to the path
    smoothness_weight: float  # Weight for control smoothness cost
    gate_weight: float  # Weight for states inside a gate's frame
    gate_miss_weight: float  # Weight for missing the next gate
    obstacle_weight: float  # Weight for coming close to an obstacle

    # Exponential discount for running costs, 0 for none.
    discount_tau: float
    # Exponential discount for the progress, 0 to reward only the progress at the horizon's end
    progress_tau: float
    miss_tau: float  # Exponential discount for missing a gate, 0 for none

    contouring_tolerance: float  # Tolerance in meters for the distance to the path
    smoothness_tolerance: float  # Tolerance for control smoothness in multiples of sigma
    # Largest distance in meters from a gate's center at which crossing its plane counts as a
    # miss; further away the plane is crossed elsewhere on the track, not at the gate
    gate_miss_radius: float
    obstacle_margin: float
    # Fraction of the largest position offset by which unrevealed obstacles are inflated
    # (1.0 covers every possible position, 0.0 disables the inflation)
    obstacle_inflation: float
    # Distance in meters by which the frame of a gate is inflated beyond the drone's radius while
    # the gate's true pose is not revealed yet, 0 for none
    gate_margin: float = 0.0

    # Corridor around the path, after MPCC++ (Krinner, Romero et al., RSS 2024): a square tunnel
    # that is `tunnel_width` wide to each side and up and down away from gates and narrows to the
    # gate opening at every gate, see `cost.corridor_cost`. 0 disables it
    tunnel_weight: float = 0.0
    tunnel_alpha: float = 100.0  # Slope in 1/m of the soft barrier on the tunnel's walls
    tunnel_width: float = 0.4  # Half-width in meters away from gates
    # Clearance in meters between the drone's collision sphere and the gate opening's edge at a gate
    tunnel_gate_clearance: float = 0.001
    # Distance in meters along the path from a gate at which the half-width is halfway between its
    # value at the gate and `tunnel_width`, and the length in meters over which it changes
    tunnel_d_mid: float = 0.35
    tunnel_steepness: float = 0.05


@dataclass
class DisturbanceConfig:
    """Online estimate of a constant disturbance acceleration, fed to the rollouts.

    A low-pass filter of the gap between the observed and the predicted velocity change, see
    `AttitudeMPPI._update_disturbance`.
    """

    alpha: float  # Filter gain per control step in (0, 1], 0 disables the estimate
    max: float  # Limit of the estimate per axis in m/s^2
    # Mask of the estimated axes (x, y, z); x and y add noise without a measurable bias
    axes: tuple[float, float, float]


@dataclass
class GridConfig:
    """Parameters of the time grid: short steps first, then steps that grow geometrically.

    The horizon length is chosen every control step, so that the drone reaches the gate
    `n_gates` ahead within it, and is limited to [min_length, max_length]. The number of steps
    stays the same, so the computation time does not depend on the length.
    """

    n_fine: int  # Number of leading steps with the length of the control period
    min_length: float  # Shortest horizon in seconds
    max_length: float  # Longest horizon in seconds, equal to min_length for a fixed horizon
    n_lengths: int  # Number of horizon lengths between the limits that are prepared
    n_gates: int  # Number of upcoming gates the horizon has to cover
    gate_speed: float  # Speed in m/s at which the drone is expected to reach these gates
    margin: float  # Time in seconds added to the expected time to reach them
    substep: float  # Longest time in seconds between two states checked by the cost
    # Feedback sampling only: longest time in seconds of a rollout's simulation step, 0 for
    # `substep`. If longer, the cost's checks in between are interpolated, see `mppi/feedback.py`
    feedback_substep: float = 0.0


@dataclass
class FeedbackConfig:
    """Tracking controller that the rollouts of `sampling = "feedback"` are sampled around.

    A PD controller on position and velocity with gravity compensation and a tilt limit, see
    `mppi/feedback.py`. Its reference is a point `lookahead` meters ahead of the rollout's own
    progress along the path window (pure pursuit), with the path's tangent there times a target
    speed as the desired velocity. The target speed is limited by `v_max`, by the lateral
    acceleration `a_lat_max` in curves and by braking at `a_brake` before them.
    """

    kp: tuple[float, float, float]  # Position gains in 1/s^2 (x, y, z), lateral to the path only
    kd: tuple[float, float, float]  # Velocity gains in 1/s (x, y, z)
    lookahead: float  # Distance in meters of the reference point ahead of the progress
    v_max: float  # Largest target speed in m/s
    a_lat_max: float  # Largest lateral acceleration in m/s^2 in curves
    a_brake: float  # Deceleration in m/s^2 the target speed may assume before a curve
    max_tilt: float  # Largest tilt of the thrust direction in rad
    min_thrust_acc: float  # Smallest vertical acceleration of the thrust in m/s^2
    # Acceleration in m/s^2 the target speed may assume from the drone's current speed along the
    # path ahead, 0 for none (the target jumps to v_max at once, e.g. at takeoff)
    a_accel: float = 0.0


@dataclass
class MPPIConfig:
    """Parameters of the MPPI controller."""

    horizon: int
    n_samples: int
    sigma: tuple[float, float, float, float]
    sigma_dt_exponent: float  # The noise of a step scales with (dt_control / dt)^exponent
    near_fraction: float  # Fraction of samples with noise on the first grid.n_fine steps only
    target_ess: float
    rng_seed: int
    # "open_loop": sample action sequences. "feedback": sample offsets added to a tracking
    # controller that runs inside the rollouts, see `FeedbackConfig`
    sampling: str
    # Feedback only: factor on the shifted offsets of the last step, 1 for the full warm start,
    # 0 to start every step from the tracking controller alone
    delta_decay: float
    grid: GridConfig
    costs: CostConfig
    planner: PlannerConfig
    disturbance: DisturbanceConfig
    feedback: FeedbackConfig
    # Draw the perceived gates and obstacles and the sampled rollouts into the viewer when
    # rendering. Off by default because selecting and drawing the rollouts costs time every step
    draw_plan: bool = False


def load_mppi_config(
    path: Path | str | None = DEFAULT_CONFIG_FILE,
    overrides: Mapping | None = None,
    dotlist: list[str] | None = None,
) -> MPPIConfig:
    """Load the MPPI parameters from a TOML file and apply overrides.

    Args:
        path: The controller's TOML file, None for the dataclass defaults only.
        overrides: Nested overrides with the structure of `MPPIConfig`, e.g. the `[controller.mppi]`
            section of a race config (a `ConfigDict` works too) or a benchmark's settings.
        dotlist: Overrides as `key=value` strings applied last, e.g. `["costs.gate_weight=20"]`.

    Returns:
        The parameters.

    Raises:
        omegaconf.errors.ConfigKeyError: If a key does not exist in `MPPIConfig`.
        omegaconf.errors.ValidationError: If a value cannot be converted to the field's type.
    """
    layers = [OmegaConf.structured(MPPIConfig)]
    if path is not None:
        with open(path) as f:
            layers.append(OmegaConf.create(toml.load(f)))
    if overrides:
        # ml_collections' ConfigDict is not a plain dict, OmegaConf needs one
        overrides = overrides.to_dict() if hasattr(overrides, "to_dict") else dict(overrides)
        layers.append(OmegaConf.create(overrides))
    if dotlist:
        layers.append(OmegaConf.from_dotlist(dotlist))
    return OmegaConf.to_object(OmegaConf.merge(*layers))
