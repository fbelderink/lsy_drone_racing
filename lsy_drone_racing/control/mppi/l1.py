"""L1 adaptive augmentation of the MPPI command, after Kotek et al., "L1-MPPI" (2026), Sec. III-E.

MPPI plans with the nominal `so_rpy_rotor_drag` model. The L1 controller estimates what that model
misses from the gap between an observer and the measured state, and adds a low-pass filtered
compensation to MPPI's first command: `u = u_MPPI + u_L1`.

The paper's interface is collective thrust and body rates; ours is roll, pitch, yaw angles and
collective thrust, so the rotational channel is written for the fitted attitude response
`drpy_dot = k_a * rpy + k_r * drpy + k_c * cmd`. Over the reduced state `z = [vel, drpy]`:

    z_dot = f(x, u_MPPI) + g(R) (u_L1 + sigma_m) + g_perp(R) sigma_um

- `f` is the nominal model with MPPI's command and MPPI's own lagged thrust (the L1 part is left
  out of it, Sec. III-G),
- `g = [[b3 * cmd_f_coef / m, 0], [0, diag(k_c)]]`: the matched uncertainty `sigma_m` is a thrust
  command offset in N and three angle command offsets in rad, which the command can cancel,
- `g_perp = [[b1 / m, b2 / m], [0, 0]]`: the unmatched uncertainty `sigma_um` is a force in N along
  the body x and y axes, which the command cannot cancel directly. It is estimated, not compensated.

`b1, b2, b3` are the body axes in the world frame. The thrust lag on the L1 thrust is not modelled,
as in the paper: the estimate absorbs it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import toml
from crazyflow.dynamics.so_rpy_rotor_drag.dynamics import dynamics_euler
from omegaconf import OmegaConf
from scipy.spatial.transform import Rotation as R

from lsy_drone_racing.control.mppi.config import CONFIG_DIR

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from numpy.typing import NDArray

DEFAULT_L1_CONFIG_FILE = CONFIG_DIR / "attitude_l1_mppi.toml"

# Largest observer pole times step length for which the Euler observer update stays stable with
# the piecewise-constant adaptation law: the error then evolves with factor
# 1 - x - x / (e^x - 1), x = a * Ts, which leaves (-1, 1) near x = 1.59. For small x the factor
# is about -x / 2, so the observer error vanishes within about one step for any small pole.
# A constant uncertainty sigma is estimated as e^(-x) * sigma: the poles must stay small against
# the control rate (e.g. 2/s at 50 Hz: 4 % low), unlike in L1 controllers that adapt at 500 Hz+
MAX_POLE_STEP = 1.5


@dataclass
class L1Config:
    """Parameters of the L1 augmentation."""

    a_v: float = 2.0  # observer pole of the velocity error in 1/s, see MAX_POLE_STEP
    a_w: float = 2.0  # observer pole of the roll/pitch/yaw rate error in 1/s
    omega_thrust: float = 8.0  # cutoff of the thrust compensation's low-pass filter in rad/s
    omega_att: float = 2.0  # cutoff of the angle compensation's low-pass filter in rad/s
    rotational: bool = True  # compensate the angle offsets too, False compensates only the thrust
    max_thrust: float = 0.13  # limit of the thrust compensation in N (~30 % of hover thrust)
    max_angle: float = 0.15  # limit of each angle compensation in rad
    # Cutoff in rad/s of the low-pass filter on the thrust shortfall that `AttitudeL1MPPIHybridLPF`
    # passes to MPPI's rollouts; the other controllers ignore it
    omega_shortfall: float = 2.0
    # Latency in s from the observation to the drone acting on the command. The planning state is
    # propagated over it with the last MPPI command (Sec. III-F); 0 disables it
    delay_s: float = 0.0


def load_l1_config(
    path: Path | str | None = DEFAULT_L1_CONFIG_FILE, overrides: Mapping | None = None
) -> L1Config:
    """Load the L1 parameters from a TOML file and apply overrides.

    Args:
        path: The TOML file, None for the dataclass defaults only.
        overrides: Overrides by parameter name, e.g. the `[controller.l1]` section of a race config.

    Returns:
        The parameters.

    Raises:
        omegaconf.errors.ConfigKeyError: If a key does not exist in `L1Config`.
        omegaconf.errors.ValidationError: If a value cannot be converted to the field's type.
    """
    layers = [OmegaConf.structured(L1Config)]
    if path is not None:
        with open(path) as f:
            layers.append(OmegaConf.create(toml.load(f)))
    if overrides:
        overrides = overrides.to_dict() if hasattr(overrides, "to_dict") else dict(overrides)
        layers.append(OmegaConf.create(overrides))
    return OmegaConf.to_object(OmegaConf.merge(*layers))


class L1State(NamedTuple):
    """State of the L1 controller between control steps."""

    z_hat: NDArray  # (6,) observer state [vel, drpy]
    u_l1: NDArray  # (4,) applied compensation [roll, pitch, yaw, thrust] of the last step
    u_desired: NDArray  # (4,) filtered compensation before the limits, same order
    sigma_m: NDArray  # (4,) matched uncertainty [thrust (N), roll, pitch, yaw (rad)]
    sigma_um: NDArray  # (2,) unmatched force along the body x and y axes in N


def reset_state(z: NDArray) -> L1State:
    """Start the observer at the measured `z`, with no uncertainty and no compensation."""
    return L1State(
        z_hat=np.array(z, dtype=np.float64),
        u_l1=np.zeros(4),
        u_desired=np.zeros(4),
        sigma_m=np.zeros(4),
        sigma_um=np.zeros(2),
    )


def input_matrices(rpy: NDArray, params: dict) -> tuple[NDArray, NDArray]:
    """Input matrices of the matched and the unmatched uncertainty, see the module docstring.

    Args:
        rpy: Roll, pitch, yaw in rad with shape (3,).
        params: Drone parameters of the `so_rpy_rotor_drag` model.

    Returns:
        - g: (6, 4) input matrix of `[thrust, roll, pitch, yaw]` offsets.
        - g_perp: (6, 2) input matrix of forces along the body x and y axes.
    """
    body_axes = R.from_euler("xyz", rpy).as_matrix()  # columns b1, b2, b3 in the world frame
    mass = float(params["mass"])
    g = np.zeros((6, 4))
    g[:3, 0] = body_axes[:, 2] * float(params["cmd_f_coef"]) / mass
    g[3:, 1:] = np.diag(np.asarray(params["cmd_rpy_coef"], dtype=np.float64))
    g_perp = np.zeros((6, 2))
    g_perp[:3, :] = body_axes[:, :2] / mass
    return g, g_perp


def nominal_derivative(x: NDArray, u_mppi: NDArray, params: dict) -> NDArray:
    """Derivative of `z = [vel, drpy]` in the nominal model, `f` in the module docstring.

    Args:
        x: State [pos, rpy, vel, drpy, thrust] with shape (13,), thrust lagged from MPPI's commands.
        u_mppi: MPPI's command [roll, pitch, yaw, thrust] with shape (4,).
        params: Drone parameters of the `so_rpy_rotor_drag` model.

    Returns:
        The derivative with shape (6,).
    """
    pos, rpy, vel, drpy, thrust = np.split(np.asarray(x, dtype=np.float64), [3, 6, 9, 12])
    _, _, vel_dot, drpy_dot, _ = dynamics_euler(
        pos,
        rpy,
        vel,
        drpy,
        np.asarray(u_mppi, dtype=np.float64),
        thrust,
        mass=params["mass"],
        gravity_vec=params["gravity_vec"],
        thrust_dyn_coef=params["thrust_dyn_coef"],
        acc_coef=params["acc_coef"],
        cmd_f_coef=params["cmd_f_coef"],
        rpy_coef=params["rpy_coef"],
        rpy_rates_coef=params["rpy_rates_coef"],
        cmd_rpy_coef=params["cmd_rpy_coef"],
        drag_matrix=params["drag_matrix"],
    )
    return np.concatenate((vel_dot, drpy_dot))


def observer_poles(cfg: L1Config) -> NDArray:
    """Poles `a` of the observer, `A_s = -diag(a)`, with shape (6,)."""
    return np.array([cfg.a_v] * 3 + [cfg.a_w] * 3)


def adaptation_law(
    z_tilde: NDArray, g: NDArray, g_perp: NDArray, poles: NDArray, ts: float
) -> tuple[NDArray, NDArray]:
    """Piecewise-constant adaptation law, eq. (19): `sigma = -G^-1 Phi^-1 e^(A_s Ts) z_tilde`.

    With the diagonal `A_s = -diag(a)`, `Phi = A_s^-1 (e^(A_s Ts) - I)` is diagonal too.

    Args:
        z_tilde: Observer error `z_hat - z` with shape (6,).
        g: (6, 4) matched input matrix.
        g_perp: (6, 2) unmatched input matrix.
        poles: Observer poles `a` with shape (6,).
        ts: Adaptation step in s.

    Returns:
        - sigma_m: (4,) matched uncertainty.
        - sigma_um: (2,) unmatched uncertainty.
    """
    decay = np.exp(-poles * ts)
    phi = (1.0 - decay) / poles
    sigma = -np.linalg.solve(np.hstack((g, g_perp)), decay * z_tilde / phi)
    return sigma[:4], sigma[4:]


def low_pass(u_prev: NDArray, sigma_m: NDArray, omega: NDArray, ts: float) -> NDArray:
    """Control law, eq. (20): first-order low-pass filter of `-sigma_m`, one cutoff per channel.

    Args:
        u_prev: Last compensation in the order of `sigma_m` with shape (4,).
        sigma_m: Matched uncertainty [thrust, roll, pitch, yaw] with shape (4,).
        omega: Cutoff frequencies in rad/s with shape (4,).
        ts: Step length in s.

    Returns:
        The compensation [thrust, roll, pitch, yaw] with shape (4,).
    """
    decay = np.exp(-omega * ts)
    return u_prev * decay - sigma_m * (1.0 - decay)


def l1_step(
    state: L1State,
    z: NDArray,
    x: NDArray,
    u_mppi: NDArray,
    params: dict,
    cfg: L1Config,
    ts: float,
    lo: NDArray,
    hi: NDArray,
    filter_desired: bool = False,
) -> tuple[L1State, NDArray]:
    """One step of the L1 controller: estimate, compensate, and advance the observer.

    Args:
        state: The L1 state of the last step.
        z: Measured `[vel, drpy]` with shape (6,).
        x: Measured state [pos, rpy, vel, drpy, thrust] with shape (13,), the thrust lagged from
            MPPI's commands only.
        u_mppi: MPPI's command [roll, pitch, yaw, thrust] with shape (4,).
        params: Drone parameters of the `so_rpy_rotor_drag` model.
        cfg: Parameters of the L1 controller.
        ts: Control step in s.
        lo: Lower limits of the command with shape (4,).
        hi: Upper limits of the command with shape (4,).
        filter_desired: Run the low-pass filter on the compensation before the limits, so that
            `u_desired` converges to the full `-sigma_m` while the limits hold back `u_l1`. False
            filters the applied compensation, so the filter never runs ahead of the limits.

    Returns:
        - state: The updated L1 state. Its `u_l1` is the compensation actually applied, after the
          limits, `u_desired` the one before them, both in the order [roll, pitch, yaw, thrust].
        - action: The command `u_MPPI + u_L1` within `[lo, hi]` with shape (4,).
    """
    z = np.asarray(z, dtype=np.float64)
    u_mppi = np.asarray(u_mppi, dtype=np.float64)
    g, g_perp = input_matrices(x[3:6], params)
    poles = observer_poles(cfg)
    sigma_m, sigma_um = adaptation_law(state.z_hat - z, g, g_perp, poles, ts)

    # The filter runs in the order of sigma_m: [thrust, roll, pitch, yaw]
    omega = np.array([cfg.omega_thrust] + [cfg.omega_att] * 3)
    u_prev = np.roll(state.u_desired if filter_desired else state.u_l1, 1)  # [r,p,y,T] -> [T,r,p,y]
    desired = low_pass(u_prev, sigma_m, omega, ts)
    limit = np.array([cfg.max_thrust] + [cfg.max_angle if cfg.rotational else 0.0] * 3)
    comp = np.clip(desired, -limit, limit)

    action = np.clip(u_mppi + np.roll(comp, -1), lo, hi)
    u_l1 = action - u_mppi  # what was applied, so the observer and the filter see the clipping

    # Observer, eq. (21), with the compensation in the order of g's columns
    z_dot = (
        nominal_derivative(x, u_mppi, params)
        + g @ (np.roll(u_l1, 1) + sigma_m)
        + g_perp @ sigma_um
        - poles * (state.z_hat - z)
    )
    z_hat = state.z_hat + ts * z_dot
    new_state = L1State(
        z_hat=z_hat, u_l1=u_l1, u_desired=np.roll(desired, -1), sigma_m=sigma_m, sigma_um=sigma_um
    )
    return new_state, action


def thrust_shortfall_acc(state: L1State, params: dict, max_acc: float) -> NDArray:
    """Acceleration of the thrust compensation that the limits held back, for MPPI's rollouts.

    If the cap or the action limits keep the L1 controller from applying all of the thrust it
    wants, the drone produces `u_desired - u_l1` N less thrust than MPPI's model predicts. As in
    `AttitudeMPPI`'s disturbance estimate, this enters the rollouts as a constant acceleration
    along the world z axis: the shortfall acts along the body z axis, which the rollouts tilt,
    but a constant tilted vector would be wrong once a rollout levels out.

    Args:
        state: The L1 state after `l1_step` with `filter_desired=True`.
        params: Drone parameters of the `so_rpy_rotor_drag` model.
        max_acc: Limit of the acceleration in m/s^2.

    Returns:
        The world-frame acceleration (3,) in m/s^2, negative z for missing thrust.
    """
    shortfall = state.u_desired[3] - state.u_l1[3]  # N of command thrust
    acc_z = -float(params["cmd_f_coef"]) * shortfall / float(params["mass"])
    return np.array([0.0, 0.0, np.clip(acc_z, -max_acc, max_acc)], dtype=np.float32)
