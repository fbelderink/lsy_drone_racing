"""Prediction model of the MPC: crazyflow's fitted `so_rpy` dynamics, and the action scaling.

State x = [pos (3), rpy (3), vel (3), rpy rates (3)] (12), input u = [roll, pitch, yaw, thrust]
(4), with angles in rad and the collective thrust command in N: the env's `attitude` action.
Positions are relative to the drone's position at the start of the horizon, so the MPC cost is
expressed in the same frame as the observation.

The `so_rpy_rotor_drag` variant adds a 13th state, the delayed thrust command (N), which follows
the commanded thrust with a first-order lag, and a linear drag in the body frame. The delayed
thrust is not observed: the controller estimates it from the commands it sent
(`update_thrust_estimate`).
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np
from crazyflow.dynamics import Dynamics, load_params
from jax import Array

N_STATE = 12  # States of the so_rpy model; the rotor-drag model adds the delayed thrust
N_INPUT = 4
SO_RPY = "so_rpy"
ROTOR_DRAG = "so_rpy_rotor_drag"
DYNAMICS = (SO_RPY, ROTOR_DRAG)


class ModelParams(NamedTuple):
    """Coefficients of the so_rpy or so_rpy_rotor_drag model (see their `dynamics_euler`).

    The two rotor-drag fields are None for the so_rpy model.
    """

    mass: float
    gravity: float  # Magnitude of the gravitational acceleration (m/s^2), pointing down
    acc_coef: float  # Thrust offset (N)
    cmd_f_coef: float  # Thrust per thrust command
    rpy_coef: Array  # (3,) 1/s^2
    rpy_rates_coef: Array  # (3,) 1/s
    cmd_rpy_coef: Array  # (3,) 1/s^2
    action_low: Array  # (4,) lower limits of [roll, pitch, yaw, thrust]
    action_high: Array  # (4,) upper limits of [roll, pitch, yaw, thrust]
    thrust_dyn_coef: float | None = None  # 1/s, rate of the thrust lag
    drag_matrix: Array | None = None  # (3, 3) body-frame drag (N s/m)


def load_model_params(drone: str, dynamics: str = SO_RPY) -> ModelParams:
    """Load a model's coefficients and the env's attitude action limits of a drone.

    Args:
        drone: Drone name, e.g. "cf21B_500".
        dynamics: "so_rpy" or "so_rpy_rotor_drag".

    Returns:
        The model parameters.

    Raises:
        ValueError: For another dynamics model.
    """
    if dynamics not in DYNAMICS:
        raise ValueError(f"Unknown MPC dynamics {dynamics!r}, expected one of {DYNAMICS}")
    p = load_params(Dynamics(dynamics), drone)
    # Limits of the env's attitude action space (`race_core.build_action_space`)
    low = np.array([-np.pi / 2, -np.pi / 2, -np.pi / 2, 4 * float(p["thrust_min"])])
    high = np.array([np.pi / 2, np.pi / 2, np.pi / 2, 4 * float(p["thrust_max"])])
    params = ModelParams(
        mass=float(p["mass"]),
        gravity=float(-np.asarray(p["gravity_vec"])[-1]),
        acc_coef=float(np.asarray(p["acc_coef"])),
        cmd_f_coef=float(np.asarray(p["cmd_f_coef"])),
        rpy_coef=jnp.asarray(p["rpy_coef"], dtype=jnp.float32),
        rpy_rates_coef=jnp.asarray(p["rpy_rates_coef"], dtype=jnp.float32),
        cmd_rpy_coef=jnp.asarray(p["cmd_rpy_coef"], dtype=jnp.float32),
        action_low=jnp.asarray(low, dtype=jnp.float32),
        action_high=jnp.asarray(high, dtype=jnp.float32),
    )
    if dynamics == SO_RPY:
        return params
    return params._replace(
        thrust_dyn_coef=float(np.asarray(p["thrust_dyn_coef"])),
        drag_matrix=jnp.asarray(p["drag_matrix"], dtype=jnp.float32),
    )


def has_thrust_state(params: ModelParams) -> bool:
    """Whether the model has the delayed thrust as 13th state (so_rpy_rotor_drag).

    Args:
        params: Model parameters.

    Returns:
        True for the rotor-drag model, False for so_rpy.
    """
    return params.thrust_dyn_coef is not None


def state_size(params: ModelParams) -> int:
    """Number of states of the model: 12 for so_rpy, 13 for so_rpy_rotor_drag.

    Args:
        params: Model parameters.

    Returns:
        The state size.
    """
    return N_STATE + int(has_thrust_state(params))


def hover_thrust(params: ModelParams) -> float:
    """Thrust command that holds the drone's weight (inverts thrust = acc_coef + cmd_f_coef * u).

    Args:
        params: Model parameters.

    Returns:
        The thrust command in N.
    """
    return (params.mass * params.gravity - params.acc_coef) / params.cmd_f_coef


def body_z_axis(rpy: Array) -> Array:
    """The drone's z-axis in the world frame for extrinsic xyz Euler angles.

    Args:
        rpy: Roll, pitch, yaw with shape (3,).

    Returns:
        The third column of R = Rz(yaw) Ry(pitch) Rx(roll), shape (3,).
    """
    sr, cr = jnp.sin(rpy[0]), jnp.cos(rpy[0])
    sp, cp = jnp.sin(rpy[1]), jnp.cos(rpy[1])
    sy, cy = jnp.sin(rpy[2]), jnp.cos(rpy[2])
    return jnp.stack((cy * sp * cr + sy * sr, sy * sp * cr - cy * sr, cp * cr))


def rotation_matrix(rpy: Array) -> Array:
    """Rotation from the body to the world frame for extrinsic xyz Euler angles.

    Args:
        rpy: Roll, pitch, yaw with shape (3,).

    Returns:
        R = Rz(yaw) Ry(pitch) Rx(roll) with shape (3, 3).
    """
    sr, cr = jnp.sin(rpy[0]), jnp.cos(rpy[0])
    sp, cp = jnp.sin(rpy[1]), jnp.cos(rpy[1])
    sy, cy = jnp.sin(rpy[2]), jnp.cos(rpy[2])
    return jnp.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


def state_derivative(x: Array, u: Array, params: ModelParams) -> Array:
    """Continuous-time so_rpy or so_rpy_rotor_drag dynamics.

    Args:
        x: State [pos, rpy, vel, rpy rates] with shape (12,), for the rotor-drag model followed by
            the delayed thrust command, shape (13,).
        u: Input [roll, pitch, yaw, thrust] with shape (4,).
        params: Model parameters.

    Returns:
        The state derivative with the shape of x.
    """
    rpy, vel, drpy = x[3:6], x[6:9], x[9:12]
    gravity = jnp.array([0.0, 0.0, -params.gravity])
    ddrpy = params.rpy_coef * rpy + params.rpy_rates_coef * drpy + params.cmd_rpy_coef * u[:3]
    if not has_thrust_state(params):
        thrust = params.acc_coef + params.cmd_f_coef * u[3]
        acc = thrust / params.mass * body_z_axis(rpy) + gravity
        return jnp.concatenate((vel, drpy, acc, ddrpy))
    delayed_thrust = x[12]
    thrust = params.acc_coef + params.cmd_f_coef * delayed_thrust
    rot = rotation_matrix(rpy)
    drag = rot @ (params.drag_matrix @ (rot.T @ vel))
    acc = (thrust * rot[:, 2] + drag) / params.mass + gravity
    thrust_rate = params.thrust_dyn_coef * (u[3] - delayed_thrust)
    return jnp.concatenate((vel, drpy, acc, ddrpy, thrust_rate[None]))


def step(x: Array, u: Array, params: ModelParams, dt: float) -> Array:
    """Advance the model by one step with RK4 and the input held constant.

    Args:
        x: State with shape (12,) or, for the rotor-drag model, (13,).
        u: Input with shape (4,).
        params: Model parameters.
        dt: Step length in s.

    Returns:
        The next state with the shape of x.
    """
    k1 = state_derivative(x, u, params)
    k2 = state_derivative(x + 0.5 * dt * k1, u, params)
    k3 = state_derivative(x + 0.5 * dt * k2, u, params)
    k4 = state_derivative(x + dt * k3, u, params)
    return x + dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def thrust_estimate_start(params: ModelParams, airborne: Array | bool) -> Array:
    """The delayed thrust estimate at the start of an episode.

    Args:
        params: Model parameters.
        airborne: Whether the drone starts hovering in the air (mid-track starts) instead of
            standing on the ground with the motors off.

    Returns:
        The hover thrust command in the air, else 0 (N).
    """
    return jnp.where(airborne, hover_thrust(params), 0.0)


def update_thrust_estimate(
    estimate: Array, command: Array, params: ModelParams, dt: float
) -> Array:
    """Advance the delayed thrust estimate by one control step with the thrust command held.

    The exact solution of the first-order lag over the step (as in `mppi.dynamics.discretize`).

    Args:
        estimate: Delayed thrust estimate before the step (N), any shape.
        command: Thrust command sent for the step (N), same shape.
        params: Parameters of the rotor-drag model.
        dt: Step length in s.

    Returns:
        The estimate after the step.
    """
    gain = 1.0 - np.exp(-params.thrust_dyn_coef * dt)
    return estimate + gain * (command - estimate)


def normalize_action(u: Array, params: ModelParams) -> Array:
    """Map an action from its limits to [-1, 1] (affine, not clipped).

    Args:
        u: Action [roll, pitch, yaw, thrust] with shape (..., 4).
        params: Model parameters with the action limits.

    Returns:
        The normalized action with shape (..., 4).
    """
    center = 0.5 * (params.action_high + params.action_low)
    half_range = 0.5 * (params.action_high - params.action_low)
    return (u - center) / half_range


def denormalize_action(a: Array, params: ModelParams) -> Array:
    """Map a normalized action to the env's action, clipped to the action limits.

    Args:
        a: Normalized action with shape (..., 4).
        params: Model parameters with the action limits.

    Returns:
        The action [roll, pitch, yaw, thrust] with shape (..., 4).
    """
    center = 0.5 * (params.action_high + params.action_low)
    half_range = 0.5 * (params.action_high - params.action_low)
    return center + half_range * jnp.clip(a, -1.0, 1.0)


def cap_thrust(u: Array, params: ModelParams, thrust_cap: float | None) -> Array:
    """Clip the thrust command of an action at a fraction of its upper limit.

    Args:
        u: Action [roll, pitch, yaw, thrust] with shape (..., 4).
        params: Model parameters with the action limits.
        thrust_cap: Fraction of the thrust limit, e.g. 0.8 for a drone with 80 % of the maximal
            thrust; None leaves the action unchanged.

    Returns:
        The action with shape (..., 4).
    """
    if thrust_cap is None:
        return u
    return u.at[..., 3].min(thrust_cap * params.action_high[3])
