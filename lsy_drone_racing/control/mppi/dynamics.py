"""Prediction model of the MPPI: crazyflow's fitted `so_rpy_rotor_drag` dynamics.

The model is deterministic and nominal: no noise, the nominal mass, and none of the simulator's
disturbances. The only correction for the gap to the real drone (or to the simulator's own model)
is `dist_acc`, a constant world-frame acceleration added to every step. It is estimated online in
`AttitudeMPPI._update_disturbance`.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from crazyflow.dynamics.so_rpy_rotor_drag.dynamics import dynamics_euler
from jax import Array
from numpy.typing import NDArray


class Discretization(NamedTuple):
    """Exact zero-order-hold discretization of the attitude and thrust dynamics, per step."""

    Ad: Array  # (H, 3, 2, 2)
    Bd: Array  # (H, 3, 2)
    thrust_gain: Array  # (H,)


class TimeGrid(NamedTuple):
    """Step lengths of the horizon and the model's discretization for each step."""

    dts: Array  # (H,)
    disc: Discretization


def geometric_steps(n_steps: int, n_fine: int, dt: float, length: float) -> NDArray:
    """Step lengths that start at the control period and grow until they fill the horizon.

    The first `n_fine` steps have length dt, every later one is longer than the one before by the
    same factor. If n_steps * dt already covers the length, the grid is uniform.

    Args:
        n_steps: Number of steps H.
        n_fine: Number of leading steps with length dt.
        dt: Control period in seconds.
        length: Length of the horizon in seconds.

    Returns:
        The step lengths in seconds with shape (H,).
    """
    n_coarse = n_steps - n_fine
    if n_coarse <= 0 or length <= n_steps * dt + 1e-9:
        return np.full(n_steps, dt, dtype=np.float32)
    powers = np.arange(1, n_coarse + 1)
    # the factor has no closed form, but the length grows monotonically with it
    lo, hi = 1.0, 2.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        too_short = dt * (n_fine + np.sum(mid**powers)) < length
        lo, hi = (mid, hi) if too_short else (lo, mid)
    return np.concatenate((np.full(n_fine, dt), dt * lo**powers)).astype(np.float32)


def build_grids(params: dict, steps: NDArray) -> TimeGrid:
    """Prepare several time grids, stacked along the first axis.

    Args:
        params: Drone parameters.
        steps: Step lengths of every grid with shape (G, H).

    Returns:
        The stacked grids, see `select_grid`.
    """
    grids = [TimeGrid(dts=jnp.asarray(dts), disc=discretize(params, dts)) for dts in steps]
    return jax.tree.map(lambda *leaves: jnp.stack(leaves), *grids)


def select_grid(grids: TimeGrid, index: Array) -> TimeGrid:
    """Pick one of the stacked grids of `build_grids`."""
    return jax.tree.map(lambda leaf: leaf[index], grids)


def resample_actions(
    U: Array, dts: Array, dts_new: Array, shift: float, hold_last: bool = True
) -> Array:
    """Shift an action sequence in time and move it to another time grid.

    The actions are held over their steps. A new step gets the old sequence's average over its
    time span, so a long step summarizes all actions it covers. Past the old horizon's end the last
    action is kept, or 0 without `hold_last`. On equal uniform grids, this drops the first and
    repeats the last action.

    Args:
        U: Action sequence with shape (H, 4).
        dts: Its step lengths with shape (H,).
        dts_new: Step lengths of the new grid with shape (H,).
        shift: Time in seconds that has passed, at which the new grid starts.
        hold_last: Whether to keep the last action past the old horizon's end, else fill with 0
            (for offsets from a feedback controller, whose tail falls back to the controller).

    Returns:
        The action sequence on the new grid with shape (H, 4).
    """
    t = jnp.concatenate((jnp.zeros(1), jnp.cumsum(dts)))
    t_new = shift + jnp.concatenate((jnp.zeros(1), jnp.cumsum(dts_new)))
    # integral of the held actions over time, extended past the end with the last action
    integral = jnp.vstack((jnp.zeros((1, U.shape[1])), jnp.cumsum(dts[:, None] * U, axis=0)))
    at_new = jax.vmap(lambda y: jnp.interp(t_new, t, y), in_axes=1, out_axes=1)(integral)
    if hold_last:
        at_new += jnp.maximum(t_new - t[-1], 0.0)[:, None] * U[-1]
    return jnp.diff(at_new, axis=0) / dts_new[:, None]


def state_derivative(x: Array, u: Array, params: dict) -> Array:
    """Continuous-time derivative of the so_rpy_rotor_drag model.

    Args:
        x: State [pos, rpy, vel, drpy, thrust] with shape (13,).
        u: Input [roll, pitch, yaw, thrust] with shape (4,).
        params: Drone parameters as returned by `crazyflow.dynamics.load_params`.

    Returns:
        The state derivative with shape (13,).
    """
    pos, rpy, vel, drpy, thrust = jnp.split(x, [3, 6, 9, 12])
    return jnp.concatenate(
        dynamics_euler(
            pos=pos,
            rpy=rpy,
            vel=vel,
            rpy_rates=drpy,
            cmd=u,
            rotor_vel=thrust,  # the model stores the lagged thrust in its rotor_vel state
            mass=params["mass"],
            gravity_vec=params["gravity_vec"],
            thrust_dyn_coef=params["thrust_dyn_coef"],
            acc_coef=params["acc_coef"],
            cmd_f_coef=params["cmd_f_coef"],
            cmd_rpy_coef=params["cmd_rpy_coef"],
            rpy_coef=params["rpy_coef"],
            rpy_rates_coef=params["rpy_rates_coef"],
            drag_matrix=params["drag_matrix"],
        )
    )


def thrust_gain(params: dict, dts: NDArray | float) -> NDArray:
    """Fraction of the gap between command and thrust that the first-order lag closes in a step.

    Exact for a command held over the step. Shared by the rollouts (`discretize`) and the
    controller's thrust estimate, so that both follow the same model.

    Args:
        params: Drone parameters.
        dts: Step length or lengths in seconds.

    Returns:
        `1 - exp(-k_t * dt)`, with the shape of `dts`.
    """
    return 1 - np.exp(-float(params["thrust_dyn_coef"]) * np.asarray(dts))


def discretize(params: dict, dts: NDArray) -> Discretization:
    """Exact zero-order-hold discretization of the linear attitude and thrust dynamics.

    Every attitude axis is the linear system
    `[a, a_dot]' = [[0, 1], [k_a, k_r]] [a, a_dot] + [0, k_c] u`
    and the thrust a first-order lag with rate `k_t`. Both are discretized exactly for each step
    length with a matrix exponential, which is stable and exact for any step length (Euler diverges
    for the roll/pitch dynamics near 0.12 s and is poor already at 0.06 s).

    Args:
        params: Drone parameters.
        dts: Step lengths with shape (H,).

    Returns:
        Dict with `Ad` (H, 3, 2, 2), `Bd` (H, 3, 2) and `thrust_gain` (H,), the fraction of the gap
        between command and thrust that is closed within a step.
    """
    from scipy.linalg import expm

    k_a, k_r, k_c = (np.asarray(params[k]) for k in ("rpy_coef", "rpy_rates_coef", "cmd_rpy_coef"))
    Ad = np.zeros((len(dts), 3, 2, 2))
    Bd = np.zeros((len(dts), 3, 2))
    for i, dt in enumerate(dts):
        for axis in range(3):
            M = np.zeros((3, 3))
            M[0, 1] = 1.0
            M[1] = [k_a[axis], k_r[axis], k_c[axis]]
            E = expm(M * dt)
            Ad[i, axis], Bd[i, axis] = E[:2, :2], E[:2, 2]

    return Discretization(
        Ad=jnp.asarray(Ad, dtype=jnp.float32),
        Bd=jnp.asarray(Bd, dtype=jnp.float32),
        thrust_gain=jnp.asarray(thrust_gain(params, dts), dtype=jnp.float32),
    )


def dynamics_step(
    x: Array,
    u: Array,
    params: dict,
    dt: Array,
    step_disc: Discretization,
    dist_acc: Array | None = None,
) -> Array:
    """Advance the so_rpy_rotor_drag model by one time step.

    The input is held constant over the step (zero-order hold), as the environment applies it.
    The model is then split by what can be solved in closed form:

    - Attitude and thrust are linear, so their zero-order-hold solution is exact (`step_disc`,
      precomputed with the matrix exponential). It is stable for any step length, where Euler on
      the attitude diverges near 0.12 s.
    - The translation is nonlinear, as the thrust direction rotates with the attitude, and has no
      closed form. Its acceleration is evaluated at both ends of the step, with the exact end
      attitude and thrust, and assumed to change linearly in between: the trapezoidal rule for the
      velocity and its double integral for the position. The local error is O(dt^3), small while
      the step is short against the thrust lag (88 ms) and the attitude response.

    A plain RK4 step on the whole state would be the straightforward alternative and about as
    accurate at 20 ms steps, but needs four model evaluations instead of two and only approximates
    the attitude. In closed-loop benchmarks it brought no gain over this scheme.

    Args:
        x: State [pos, rpy, vel, drpy, thrust] with shape (13,).
        u: Input [roll, pitch, yaw, thrust] with shape (4,).
        params: Drone parameters as returned by `crazyflow.dynamics.load_params`.
        dt: Step length in seconds.
        step_disc: This step's slice of `discretize` (`Ad` (3, 2, 2), `Bd` (3, 2), `thrust_gain`).
        dist_acc: Constant disturbance acceleration in the world frame with shape (3,), or None.

    Returns:
        The next state with shape (13,).
    """

    def acc(x: Array) -> Array:
        a = state_derivative(x, u, params)[6:9]
        return a if dist_acc is None else a + dist_acc

    pos, rpy, vel, drpy, thrust = jnp.split(x, [3, 6, 9, 12])
    att = jnp.stack((rpy, drpy), axis=-1)  # (3, 2): angle and rate per axis
    att_next = jnp.einsum("aij,aj->ai", step_disc.Ad, att) + step_disc.Bd * u[:3, None]

    thrust_next = thrust + step_disc.thrust_gain * (u[3] - thrust)
    acc0 = acc(x)
    # Acceleration at the end of the step. The end velocity is only predicted by Euler: it enters
    # the acceleration only through the small drag term, while attitude and thrust are exact
    x_end = jnp.concatenate((pos, att_next[:, 0], vel + dt * acc0, att_next[:, 1], thrust_next))
    acc1 = acc(x_end)
    vel_next = vel + 0.5 * dt * (acc0 + acc1)
    # exact for an acceleration that changes linearly over the step
    pos_next = pos + dt * vel + dt**2 / 6 * (2 * acc0 + acc1)
    return jnp.concatenate((pos_next, att_next[:, 0], vel_next, att_next[:, 1], thrust_next))


def rollout(
    x0: Array,
    U: Array,
    params: dict,
    dts: Array,
    disc: Discretization,
    dist_acc: Array | None = None,
) -> Array:
    """Simulate a control sequence starting from x0.

    Args:
        x0: Initial state with shape (13,).
        U: Control sequence with shape (H, 4). Input `k` is held for `dts[k]` seconds.
        params: Drone parameters.
        dts: Step lengths with shape (H,).
        disc: Discretization of every step, see `discretize`.
        dist_acc: Constant disturbance acceleration in the world frame with shape (3,), or None.

    Returns:
        The state trajectory with shape (H + 1, 13), including x0.
    """

    def step_fn(x: Array, inputs: tuple) -> tuple[Array, Array]:
        u, dt, d = inputs
        x_next = dynamics_step(x, u, params, dt, d, dist_acc)
        return x_next, x_next

    _, outputs = jax.lax.scan(step_fn, x0, (U, dts, disc))
    return jnp.vstack((x0, outputs))


def hover_thrust(params: dict) -> float:
    """Thrust command that holds the drone's weight.

    Inverted from force = acc_coef + cmd_f_coef * cmd.
    """
    return float(
        (params["mass"] * -params["gravity_vec"][-1] - params["acc_coef"]) / params["cmd_f_coef"]
    )


def action_limits(params: dict, max_angle: float = 1.0) -> tuple[Array, Array]:
    """Lower and upper limits of [roll, pitch, yaw, thrust].

    Args:
        params: Drone parameters.
        max_angle: Largest roll and pitch in rad, per axis.

    Returns:
        The lower and the upper limits, both with shape (4,).
    """
    lo = jnp.array([-max_angle, -max_angle, -1.0, 4 * params["thrust_min"]])
    hi = jnp.array([max_angle, max_angle, 1.0, 4 * params["thrust_max"]])
    return (lo, hi)
