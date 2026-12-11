"""Prediction model of the MPC: crazyflow's fitted `so_rpy` dynamics, and the action scaling.

State x = [pos (3), rpy (3), vel (3), rpy rates (3)] (12), input u = [roll, pitch, yaw, thrust]
(4), with angles in rad and the collective thrust command in N: the env's `attitude` action.
Positions are relative to the drone's position at the start of the horizon, so the MPC cost is
expressed in the same frame as the observation.
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np
from crazyflow.dynamics import Dynamics, load_params
from jax import Array

N_STATE = 12
N_INPUT = 4


class ModelParams(NamedTuple):
    """Coefficients of the so_rpy model (see `crazyflow.dynamics.so_rpy.dynamics_euler`)."""

    mass: float
    gravity: float  # Magnitude of the gravitational acceleration (m/s^2), pointing down
    acc_coef: float  # Thrust offset (N)
    cmd_f_coef: float  # Thrust per thrust command
    rpy_coef: Array  # (3,) 1/s^2
    rpy_rates_coef: Array  # (3,) 1/s
    cmd_rpy_coef: Array  # (3,) 1/s^2
    action_low: Array  # (4,) lower limits of [roll, pitch, yaw, thrust]
    action_high: Array  # (4,) upper limits of [roll, pitch, yaw, thrust]


def load_model_params(drone: str) -> ModelParams:
    """Load the so_rpy coefficients and the env's attitude action limits of a drone.

    Args:
        drone: Drone name, e.g. "cf21B_500".

    Returns:
        The model parameters.
    """
    p = load_params(Dynamics.so_rpy, drone)
    # Limits of the env's attitude action space (`race_core.build_action_space`)
    low = np.array([-np.pi / 2, -np.pi / 2, -np.pi / 2, 4 * float(p["thrust_min"])])
    high = np.array([np.pi / 2, np.pi / 2, np.pi / 2, 4 * float(p["thrust_max"])])
    return ModelParams(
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


def state_derivative(x: Array, u: Array, params: ModelParams) -> Array:
    """Continuous-time so_rpy dynamics.

    Args:
        x: State [pos, rpy, vel, rpy rates] with shape (12,).
        u: Input [roll, pitch, yaw, thrust] with shape (4,).
        params: Model parameters.

    Returns:
        The state derivative with shape (12,).
    """
    rpy, vel, drpy = x[3:6], x[6:9], x[9:12]
    thrust = params.acc_coef + params.cmd_f_coef * u[3]
    gravity = jnp.array([0.0, 0.0, -params.gravity])
    acc = thrust / params.mass * body_z_axis(rpy) + gravity
    ddrpy = params.rpy_coef * rpy + params.rpy_rates_coef * drpy + params.cmd_rpy_coef * u[:3]
    return jnp.concatenate((vel, drpy, acc, ddrpy))


def step(x: Array, u: Array, params: ModelParams, dt: float) -> Array:
    """Advance the model by one step with RK4 and the input held constant.

    Args:
        x: State with shape (12,).
        u: Input with shape (4,).
        params: Model parameters.
        dt: Step length in s.

    Returns:
        The next state with shape (12,).
    """
    k1 = state_derivative(x, u, params)
    k2 = state_derivative(x + 0.5 * dt * k1, u, params)
    k3 = state_derivative(x + 0.5 * dt * k2, u, params)
    k4 = state_derivative(x + dt * k3, u, params)
    return x + dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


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
