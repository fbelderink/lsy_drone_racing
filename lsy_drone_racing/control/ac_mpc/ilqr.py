"""Differentiable MPC: one iteration of iLQR on a diagonal quadratic cost.

The problem follows the convention of `mpc.pytorch` (Amos et al., 2018), which the paper uses:
with tau_t = [x_t, u_t] and T stages,

    min_u  sum_{t=0}^{T-1}  1/2 tau_t' diag(q_t) tau_t + p_t' tau_t
    s.t.   x_0 given,  x_{t+1} = f(x_t, u_t).

The last input only enters its own cost term. The iteration linearizes the dynamics around a
hover rollout and solves the resulting LQR problem exactly (Riccati recursion), without a line
search. Only the first input is applied, and since x_0 is fixed it is u_0 = u_nom_0 + k_0. The
action is a closed-form function of the cost, so `jax.grad` through `solve` gives the exact
gradient of the applied action with respect to the cost.

Optionally, the first input's thrust is bounded from above (`thrust_cap`): if the unconstrained
thrust exceeds the bound, the thrust is fixed at it and roll, pitch and yaw minimize the first
stage's quadratic model (its cost plus the cost-to-go of the later stages) for that thrust. This
is the exact solution of the bounded first-stage problem; the later stages stay unconstrained.

The cost map always gives costs for tau = [12 states, 4 inputs]. With the so_rpy_rotor_drag model,
the 13th state (the delayed thrust) gets the fixed cost `THRUST_STATE_COST` with no linear term,
so the same network output works with both models. States of 13 entries can also be given to the
so_rpy model, which ignores the 13th.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import Array

from lsy_drone_racing.control.ac_mpc.model import (
    N_STATE,
    ModelParams,
    has_thrust_state,
    hover_thrust,
    state_size,
    step,
)

THRUST_STATE_COST = 0.1  # Hessian entry of the delayed thrust state (the cost map's Q_MIN)


def nominal_inputs(x0: Array, horizon: int, params: ModelParams) -> Array:
    """The linearization inputs: level attitude at the current yaw and hover thrust.

    Args:
        x0: Initial state with shape (n,).
        horizon: Number of stages T.
        params: Model parameters.

    Returns:
        The inputs with shape (T, 4).
    """
    u = jnp.array([0.0, 0.0, 0.0, hover_thrust(params)]).at[2].set(x0[5])
    return jnp.tile(u, (horizon, 1))


def linearize(xs: Array, us: Array, params: ModelParams, dt: float) -> Array:
    """Jacobians F_t = [df/dx, df/du] of the discrete dynamics along a trajectory.

    Args:
        xs: States with shape (T, n).
        us: Inputs with shape (T, 4).
        params: Model parameters.
        dt: Step length in s.

    Returns:
        F with shape (T, n, n + 4).
    """

    def jac(x: Array, u: Array) -> Array:
        dfdx, dfdu = jax.jacfwd(step, argnums=(0, 1))(x, u, params, dt)
        return jnp.concatenate((dfdx, dfdu), axis=-1)

    return jax.vmap(jac)(xs, us)


def rollout(x0: Array, us: Array, params: ModelParams, dt: float) -> Array:
    """States x_0 ... x_{T-1} reached with the inputs u_0 ... u_{T-2}.

    Args:
        x0: Initial state with shape (n,).
        us: Inputs with shape (T, 4); the last one is not simulated.
        params: Model parameters.
        dt: Step length in s.

    Returns:
        The states with shape (T, n).
    """

    def step_fn(x: Array, u: Array) -> tuple[Array, Array]:
        return step(x, u, params, dt), x

    _, xs = jax.lax.scan(step_fn, x0, us)
    return xs


def lqr_gains(F: Array, cost_diag: Array, cost_grad: Array) -> tuple[Array, Array, Array, Array]:
    """Riccati recursion of the LQR problem in the deviations from the nominal trajectory.

    Args:
        F: Dynamics Jacobians with shape (T, n, n + 4); the last stage has no successor and is
            ignored.
        cost_diag: Diagonal of the stage cost Hessians with shape (T, n + 4).
        cost_grad: Stage cost gradients at the nominal trajectory with shape (T, n + 4).

    Returns:
        Feedforward terms k with shape (T, 4), feedback gains K with shape (T, 4, n), and the
        input Hessians Q_uu with shape (T, 4, 4) and gradients q_u with shape (T, 4) of each
        stage's quadratic model (stage cost plus cost-to-go).
    """
    n = F.shape[1]
    F = F.at[-1].set(0.0)  # x_T is not part of the problem

    def backward(carry: tuple[Array, Array], stage: tuple) -> tuple[tuple, tuple]:
        V, v = carry
        F_t, c_diag, c_grad = stage
        Q = jnp.diag(c_diag) + F_t.T @ V @ F_t
        q = c_grad + F_t.T @ v
        Q_xx, Q_xu, Q_ux, Q_uu = Q[:n, :n], Q[:n, n:], Q[n:, :n], Q[n:, n:]
        Q_uu = 0.5 * (Q_uu + Q_uu.T)
        q_x, q_u = q[:n], q[n:]
        K = -jnp.linalg.solve(Q_uu, Q_ux)
        k = -jnp.linalg.solve(Q_uu, q_u)
        V = Q_xx + Q_xu @ K + K.T @ Q_ux + K.T @ Q_uu @ K
        V = 0.5 * (V + V.T)
        v = q_x + Q_xu @ k + K.T @ q_u + K.T @ Q_uu @ k
        return (V, v), (k, K, Q_uu, q_u)

    init = (jnp.zeros((n, n)), jnp.zeros(n))
    _, (k, K, Q_uu, q_u) = jax.lax.scan(backward, init, (F, cost_diag, cost_grad), reverse=True)
    return k, K, Q_uu, q_u


def capped_step(du: Array, u_nom: Array, Q_uu: Array, q_u: Array, thrust_cap: float) -> Array:
    """Input step of one stage with the thrust bounded from above.

    Minimizes 1/2 du' Q_uu du + q_u' du subject to u_nom[3] + du[3] <= thrust_cap. With Q_uu
    positive definite, the bound is either inactive (the unconstrained step du) or the thrust lies
    on it and the other inputs minimize the quadratic for that thrust step.

    Args:
        du: Unconstrained step -Q_uu^-1 q_u with shape (4,).
        u_nom: Nominal input with shape (4,).
        Q_uu: Input Hessian of the stage's quadratic model with shape (4, 4).
        q_u: Input gradient of the stage's quadratic model with shape (4,).
        thrust_cap: Upper bound of the thrust command in N, above the nominal thrust.

    Returns:
        The bounded step with shape (4,).
    """
    thrust_step = thrust_cap - u_nom[3]
    angles_step = -jnp.linalg.solve(Q_uu[:3, :3], q_u[:3] + Q_uu[:3, 3] * thrust_step)
    capped = jnp.append(angles_step, thrust_step)
    return jnp.where(u_nom[3] + du[3] > thrust_cap, capped, du)


def full_cost(cost_diag: Array, cost_lin: Array, params: ModelParams) -> tuple[Array, Array]:
    """The stage costs over the model's tau, from the cost map's costs over 12 states and 4 inputs.

    Args:
        cost_diag: Hessian diagonals over [12 states, 4 inputs] with shape (T, 16).
        cost_lin: Linear terms with shape (T, 16).
        params: Model parameters.

    Returns:
        Hessian diagonals and linear terms with shape (T, n + 4): unchanged for so_rpy; for the
        rotor-drag model with the fixed cost of the delayed thrust inserted after the 12 states.
    """
    if not has_thrust_state(params):
        return cost_diag, cost_lin
    horizon = cost_diag.shape[0]
    thrust_diag = jnp.full((horizon, 1), THRUST_STATE_COST)
    thrust_lin = jnp.zeros((horizon, 1))
    cost_diag = jnp.concatenate((cost_diag[:, :N_STATE], thrust_diag, cost_diag[:, N_STATE:]), 1)
    cost_lin = jnp.concatenate((cost_lin[:, :N_STATE], thrust_lin, cost_lin[:, N_STATE:]), 1)
    return cost_diag, cost_lin


def solve(
    x0: Array,
    cost_diag: Array,
    cost_lin: Array,
    params: ModelParams,
    dt: float,
    thrust_cap: float | None = None,
) -> Array:
    """First input of one iLQR iteration from a hover rollout.

    Args:
        x0: Initial state with shape (12,) or (13,): [pos, rpy, vel, rpy rates], optionally
            followed by the delayed thrust estimate, which the rotor-drag model needs and so_rpy
            ignores.
        cost_diag: Diagonal q_t of the stage cost Hessians over [12 states, 4 inputs] with shape
            (T, 16), positive.
        cost_lin: Linear terms p_t of the stage costs with shape (T, 16).
        params: Model parameters.
        dt: Step length in s.
        thrust_cap: Optional upper bound of the first input's thrust command in N.

    Returns:
        The input u_0 = [roll, pitch, yaw, thrust] with shape (4,), not clipped to the action
        limits; with `thrust_cap`, its thrust is at most the cap.
    """
    x0 = x0[: state_size(params)]
    cost_diag, cost_lin = full_cost(cost_diag, cost_lin, params)
    horizon = cost_diag.shape[0]
    us = nominal_inputs(x0, horizon, params)
    xs = rollout(x0, us, params, dt)
    taus = jnp.concatenate((xs, us), axis=-1)
    F = linearize(xs, us, params, dt)
    cost_grad = cost_diag * taus + cost_lin
    k, _, Q_uu, q_u = lqr_gains(F, cost_diag, cost_grad)
    if thrust_cap is None:
        return us[0] + k[0]
    return us[0] + capped_step(k[0], us[0], Q_uu[0], q_u[0], thrust_cap)
