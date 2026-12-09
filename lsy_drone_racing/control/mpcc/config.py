"""Parameters of the MPPI contouring controllers: the schema and the loader.

The dataclasses define which parameters exist, their types and meaning. The values live in one
TOML file per controller in `config/controllers/`, kept at full precision: the closed loop
amplifies even rounding-level changes of the weights into different flights. The loader merges,
in this order:

1. the controller's TOML file,
2. overrides by parameter name, e.g. from `scripts/tune_mpcc.py` via `config.controller.params`.

Overrides name a parameter without its section (e.g. "q_lag", not "weights.q_lag"), so every
parameter name is unique within a schema. Unknown names and values of the wrong type raise an
error, and so do parameters missing from the TOML file.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar, get_type_hints

import jax.numpy as jnp
import toml
from omegaconf import OmegaConf

if TYPE_CHECKING:
    from collections.abc import Mapping

    from jax import Array

CONFIG_DIR = Path(__file__).parents[3] / "config" / "controllers"

Schema = TypeVar("Schema")


@dataclass
class SamplingParams:
    """How `MPPIMPCC` samples the command and progress sequences.

    Attributes:
        n_samples: Number of sampled sequences per control step.
        sigma_roll_pitch: Standard deviation of the roll and pitch command noise in rad.
        sigma_thrust: Standard deviation of the collective thrust command noise in N.
        sigma_dv_theta: Standard deviation of the progress acceleration noise in m/s^2.
        target_ess: Desired effective sample size as a fraction of n_samples, which sets the
            softmin temperature, see `mppi/update.adaptive_lambda`.
    """

    n_samples: int
    sigma_roll_pitch: float
    sigma_thrust: float
    sigma_dv_theta: float
    target_ess: float

    @property
    def sigma(self) -> Array:
        """Command noise per channel (roll, pitch, yaw, thrust) with shape (4,).

        The yaw is not sampled: all samples keep the nominal yaw command.
        """
        return jnp.array([self.sigma_roll_pitch, self.sigma_roll_pitch, 0.0, self.sigma_thrust])


@dataclass
class CollisionWeights:
    """Obstacle and crash cost, see `mppi_mpcc.collision_cost` and `mppi_mpcc.gate_pass_reward`.

    After Williams et al., "Model Predictive Path Integral Control using Covariance Variable
    Importance Sampling", 2015: w_obs * exp(-d^2 / (2 obstacle_sigma^2)) on the clearance d to the
    nearest obstacle, and w_crash for every step after a crash.

    Attributes:
        w_obs: Obstacle cost at zero clearance.
        obstacle_sigma: Decay length in meters of the obstacle cost.
        w_crash: Cost per step from the first crash to the end of the horizon.
        w_gate_pass: Reward for passing one of the next gates through its opening. Only used by
            controllers that check gate crossings (`MPPIMPCC(gate_crossings=True)`).
    """

    w_obs: float
    obstacle_sigma: float
    w_crash: float
    w_gate_pass: float


@dataclass
class ProgressLimitParams:
    """Hard limits on the progress states, see `mpcc/cost.ProgressLimits`."""

    v_max: float  # Maximum progress speed in m/s
    dv_max: float  # Maximum magnitude of a sampled progress acceleration in m/s^2
    # Maximum progress speed in m/s where the path is near a gate whose pose is not revealed yet
    v_slow: float
    # How much faster in m/s than the drone's own speed along the path the progress may start a step
    slack: float


@dataclass
class ContouringWeights:
    """Weights of the MPCC cost of `mpcc/cost.py`.

    Attributes:
        q_nom: Contour weight away from gates, balanced against the progress reward mu: lower
            values let the drone drift off the path at speed.
        q_wp: Additional contour weight at a gate's center, high so gates are not cut.
        gate_sigma: Width in meters of the Gaussian around each gate.
        q_lag: Lag weight, high so that theta stays a good estimate of the closest point. Must
            outweigh mu, or the progress runs ahead of the drone and it cuts corners.
        q_rates: Weight for the rpy rates.
        r_du: Weights for the command changes per channel (roll, pitch, yaw, thrust).
        r_dv_theta: Weight for changes of the progress speed.
        mu: Reward for progress speed.
    """

    q_nom: float
    q_wp: float
    gate_sigma: float
    q_lag: float
    q_rates: float
    r_du: list[float]
    r_dv_theta: float
    mu: float


@dataclass
class VisualizationParams:
    """What the controller draws in the simulator's viewer when rendering is on.

    The reference path, the planned part of it and the progress are always drawn, see
    `mppi/visualization.Visualizer`.

    Attributes:
        rollouts: Whether to draw the sampled rollouts by weight and the mean path.
        perception: Whether to draw the perceived gates and obstacles, with their earlier
            perceived poses.
    """

    rollouts: bool
    perception: bool


@dataclass
class CorridorVisualizationParams(VisualizationParams):
    """What MPCC++ draws: `VisualizationParams` and its tunnel.

    Attributes:
        corridor: Whether to draw the tunnel around the path as transparent walls.
    """

    corridor: bool


@dataclass
class ContouringParams:
    """Parameters of an MPPI controller on the MPCC cost (`mppi_mpcc.ContouringObjective`).

    Attributes:
        horizon: Number of planning steps of length 1 / env.freq.
        a_lat: Sideways acceleration in m/s^2 of the progress speed profile in turns, see
            `mpcc/path.speed_profile`.
        a_brake: Deceleration in m/s^2 of the progress speed profile before turns.
        weights: Weights of the MPCC cost.
        limits: Limits of the progress states.
        collision: Obstacle and crash cost weights.
        sampling: Number of samples and noise levels of the MPPI update.
        visualization: What is drawn when rendering.
    """

    horizon: int
    a_lat: float
    a_brake: float
    weights: ContouringWeights
    limits: ProgressLimitParams
    collision: CollisionWeights
    sampling: SamplingParams
    visualization: VisualizationParams


@dataclass
class MPCCPPWeights:
    """Weights of the MPCC++ cost of `mpcc/cost_pp.py`.

    Attributes:
        q_lag: Lag weight.
        q_contour_h: Contour weight along the tunnel's horizontal axis.
        q_contour_v: Contour weight along the tunnel's upward axis.
        q_rates_rp: Weight for the roll and pitch rates.
        q_rates_yaw: Weight for the yaw rate.
        r_du: Weights for the command changes per channel (roll, pitch, yaw, thrust).
        r_v_theta: Weight for the squared progress speed. The preferred progress speed is
            mu / (2 * r_v_theta).
        r_v_theta_unrevealed: Additional weight for the squared progress speed near a gate whose
            pose is not revealed yet, see `cost_pp.progress_speed_weight`.
        slow_sigma: Distance in meters over which the additional weight fades in.
        mu: Reward for progress speed.
        w_tunnel: Weight of the tunnel barrier.
        alpha: Slope of the tunnel barrier in 1/m.
    """

    q_lag: float
    q_contour_h: float
    q_contour_v: float
    q_rates_rp: float
    q_rates_yaw: float
    r_du: list[float]
    r_v_theta: float
    r_v_theta_unrevealed: float
    slow_sigma: float
    mu: float
    w_tunnel: float
    alpha: float


@dataclass
class MPCCPPParams:
    """Parameters of the MPCC++ controller (`cost_pp.CorridorObjective`).

    Attributes:
        horizon: Number of planning steps of length 1 / env.freq.
        tunnel_w_nominal: Tunnel half-width in meters away from gates.
        a_lat: Sideways acceleration in m/s^2 of the progress speed profile in turns, see
            `mpcc/path.speed_profile`.
        a_brake: Deceleration in m/s^2 of the progress speed profile before turns.
        weights: Weights of the MPCC++ cost.
        collision: Obstacle and crash cost weights.
        sampling: Number of samples and noise levels of the MPPI update.
        visualization: What is drawn when rendering.
    """

    horizon: int
    tunnel_w_nominal: float
    a_lat: float
    a_brake: float
    weights: MPCCPPWeights
    collision: CollisionWeights
    sampling: SamplingParams
    visualization: CorridorVisualizationParams


@dataclass
class GridParams:
    """Non-uniform time grids of the feedback MPCC++ controller, see `mpcc/feedback_mpcc.py`.

    As `[grid]` of `attitude_mppi.toml`: one grid per horizon length, and every step the shortest
    horizon that reaches the gate `n_gates` ahead at `gate_speed`, plus `margin`.

    Attributes:
        n_fine: Number of leading steps with the control period, see `geometric_steps`.
        min_length: Shortest horizon in seconds.
        max_length: Longest horizon in seconds.
        n_lengths: Number of prepared horizon lengths between the two.
        n_gates: The horizon reaches the n_gates-th gate ahead.
        gate_speed: Speed in m/s assumed for reaching it.
        margin: Time in seconds added to the time to reach it.
        substep: Longest sub-step in seconds of the rollouts, at which the cost is evaluated.
    """

    n_fine: int
    min_length: float
    max_length: float
    n_lengths: int
    n_gates: int
    gate_speed: float
    margin: float
    substep: float


@dataclass
class TrackingParams:
    """Tracking controller inside the rollouts, see `mppi/feedback.tracking_action`.

    Attributes:
        kp: Position gains in 1/s^2 (x, y, z), across the path only.
        kd: Velocity gains in 1/s (x, y, z).
        lookahead: Distance in meters of the pursued path point ahead of the rollout's progress.
        k_lag: Gain in 1/s on the drone's lag behind the progress, added to the speed reference.
            Without it, drag leaves the drone ever further behind the progress.
        max_tilt: Largest tilt of the thrust direction in rad.
        min_thrust_acc: Smallest vertical acceleration of the thrust in m/s^2.
    """

    kp: list[float]
    kd: list[float]
    lookahead: float
    k_lag: float
    max_tilt: float
    min_thrust_acc: float


@dataclass
class FeedbackMPCCPPParams(MPCCPPParams):
    """Parameters of MPCC++ with feedback sampling (`mpcc/feedback_mpcc.py`).

    `horizon` is the number of grid steps, which span 1 / env.freq to the grid's length.

    Attributes:
        discount_tau: Time constant in seconds of the cost's discount exp(-t / discount_tau).
        sigma_dt_exponent: The offset and progress acceleration noise of a grid step of length dt
            is the sampling sigma times (control period / dt) ** sigma_dt_exponent: longer steps
            get less noise.
        delta_decay: Factor on the warm-started offsets.
        grid: The time grids.
        tracking: The tracking controller in the rollouts.
    """

    discount_tau: float
    sigma_dt_exponent: float
    delta_decay: float
    grid: GridParams
    tracking: TrackingParams


def weights_dict(weights: Any) -> dict:
    """Cost weights as the dict that the jitted costs take.

    Scalars stay Python floats and "r_du" becomes a float32 array, so that new values do not
    recompile the jitted MPPI update.

    Args:
        weights: A weights dataclass with an "r_du" field, e.g. `ContouringWeights`.

    Returns:
        The weights by name.
    """
    weights = dataclasses.asdict(weights)
    weights["r_du"] = jnp.asarray(weights["r_du"], dtype=jnp.float32)
    return weights


def parameter_paths(schema: type) -> dict[str, tuple[str, ...]]:
    """Section path of every parameter of a schema, by the parameter's name.

    Args:
        schema: A parameter dataclass whose fields are values or nested dataclasses.

    Returns:
        The path of field names from the schema to each parameter, e.g. ("weights", "q_lag").

    Raises:
        ValueError: If two parameters share a name, so overrides by name would be ambiguous.
    """
    paths = {}
    for f in dataclasses.fields(schema):
        field_type = _field_type(schema, f.name)
        if dataclasses.is_dataclass(field_type):
            sub_paths = {name: (f.name, *p) for name, p in parameter_paths(field_type).items()}
        else:
            sub_paths = {f.name: (f.name,)}
        for name, path in sub_paths.items():
            if name in paths:
                raise ValueError(f"Parameter name {name} appears twice in {schema.__name__}")
            paths[name] = path
    return paths


def nest_overrides(schema: type, overrides: Mapping[str, Any]) -> dict:
    """Convert overrides by parameter name to the nested structure of the schema.

    Values of integer parameters are rounded, since the tuner searches them on a continuous scale.

    Args:
        schema: The parameter dataclass.
        overrides: New values by parameter name, e.g. {"q_lag": 100.0, "horizon": 33.4}.

    Returns:
        The overrides as nested dicts, e.g. {"weights": {"q_lag": 100.0}, "horizon": 33}.

    Raises:
        KeyError: If a name is not a parameter of the schema.
    """
    paths = parameter_paths(schema)
    integer = _integer_parameters(schema)
    nested = {}
    for name, value in overrides.items():
        if name not in paths:
            raise KeyError(f"Unknown parameter of {schema.__name__}: {name}")
        if name in integer:
            value = round(value)
        elif isinstance(value, (list, tuple)):
            value = [float(v) for v in value]
        else:
            value = float(value)
        *sections, leaf = paths[name]
        section = nested
        for key in sections:
            section = section.setdefault(key, {})
        section[leaf] = value
    return nested


def load_params(
    schema: type[Schema], path: Path | str, overrides: Mapping[str, Any] | None = None
) -> Schema:
    """Load a controller's parameters from its TOML file and apply overrides by name.

    Args:
        schema: The parameter dataclass, e.g. `ContouringParams`.
        path: The controller's TOML file.
        overrides: New values by parameter name, see `nest_overrides`. A `ConfigDict` works too.

    Returns:
        The parameters.

    Raises:
        KeyError: If an override names no parameter of the schema.
        omegaconf.errors.ConfigKeyError: If the TOML file has a key that is not in the schema.
        omegaconf.errors.MissingMandatoryValue: If the TOML file lacks a parameter.
        omegaconf.errors.ValidationError: If a value cannot be converted to the field's type.
    """
    with open(path) as f:
        layers = [OmegaConf.structured(schema), OmegaConf.create(toml.load(f))]
    if overrides:
        # ml_collections' ConfigDict is not a plain dict
        overrides = overrides.to_dict() if hasattr(overrides, "to_dict") else dict(overrides)
        layers.append(OmegaConf.create(nest_overrides(schema, overrides)))
    return OmegaConf.to_object(OmegaConf.merge(*layers))


def _field_type(schema: type, name: str) -> Any:
    """Resolved type of a dataclass field, whose annotation is a string here."""
    return get_type_hints(schema)[name]


def _integer_parameters(schema: type) -> set[str]:
    """Names of the parameters of type int in a schema and its nested dataclasses."""
    names = set()
    for f in dataclasses.fields(schema):
        field_type = _field_type(schema, f.name)
        if dataclasses.is_dataclass(field_type):
            names |= _integer_parameters(field_type)
        elif field_type is int:
            names.add(f.name)
    return names


@dataclass
class PDParams:
    """Jan's PD path follower inside the rollouts of `mpcc/pd_mpcc.py`, see `mppi/feedback.py`.

    The PD controller follows the path at its own target speed: at most `pd_v_max`, limited in
    curves by the sideways acceleration `pd_a_lat` and before them by braking at `pd_a_brake`
    (`mppi/feedback.target_speeds`). The names differ from `MPCCPPParams.a_lat` and `a_brake`,
    which shape the progress speed instead.

    Attributes:
        kp: Position gains in 1/s^2 (x, y, z), across the path only.
        kd: Velocity gains in 1/s (x, y, z).
        lookahead: Distance in meters of the pursued path point ahead of the rollout's progress.
        pd_v_max: Largest target speed in m/s.
        pd_a_lat: Largest sideways acceleration in m/s^2 of the target speed in curves.
        pd_a_brake: Deceleration in m/s^2 the target speed may assume before a curve.
        pd_a_accel: Acceleration in m/s^2 of the target speed from the drone's speed, 0 for none.
        max_tilt: Largest tilt of the thrust direction in rad.
        min_thrust_acc: Smallest vertical acceleration of the thrust in m/s^2.
    """

    kp: list[float]
    kd: list[float]
    lookahead: float
    pd_v_max: float
    pd_a_lat: float
    pd_a_brake: float
    pd_a_accel: float
    max_tilt: float
    min_thrust_acc: float


@dataclass
class PDMPCCPPParams(MPCCPPParams):
    """Parameters of MPCC++ with samples around a PD path follower (`mpcc/pd_mpcc.py`).

    Attributes:
        delta_decay: Factor on the shifted offsets of the last step, 1 for the full warm start.
        pd: The PD path follower.
    """

    delta_decay: float
    pd: PDParams
