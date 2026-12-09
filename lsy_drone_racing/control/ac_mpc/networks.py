"""Actor and critic networks of AC-MPC and of the AC-MLP baseline.

AC-MPC's actor is the cost map followed by the differentiable MPC; AC-MLP's actor outputs the
normalized action directly. Both return the mean of the Gaussian exploration policy in normalized
action space ([-1, 1] by the env's action limits).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import flax.linen as nn
import jax
import jax.numpy as jnp
from jax import Array

from lsy_drone_racing.control.ac_mpc.ilqr import solve
from lsy_drone_racing.control.ac_mpc.model import (
    N_INPUT,
    N_STATE,
    ModelParams,
    hover_thrust,
    normalize_action,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

HIDDEN = (256, 256)
# Bounds of the cost map (paper, Sec. III-G, and the public AC-MPC code): Q in [Q_MIN, Q_MIN +
# Q_RANGE], linear terms in [-P_RANGE / 2, P_RANGE / 2]. The thrust's linear term is negative and
# scaled with the hover thrust, so that the network's initial output (sigmoid 0.5) asks for hover.
Q_MIN = 0.1
Q_RANGE = 1e5
P_RANGE = 1e5
THRUST_INDEX = N_STATE + 3  # Index of the thrust command in tau = [x, u]
TAU_DIM = N_STATE + N_INPUT

Mode = Literal["mpc", "mlp"]


class MLP(nn.Module):
    """Fully connected network with ReLU activations and orthogonal initialization.

    Attributes:
        out_dim: Output size.
        hidden: Sizes of the hidden layers.
        out_scale: Scale of the output layer's initialization; small values start the policy
            close to its bias (as in common PPO implementations).
    """

    out_dim: int
    hidden: Sequence[int] = HIDDEN
    out_scale: float = 1.0

    @nn.compact
    def __call__(self, x: Array) -> Array:
        """Evaluate the network.

        Args:
            x: Input with shape (..., n_in).

        Returns:
            Output with shape (..., out_dim).
        """
        for width in self.hidden:
            x = nn.Dense(width, kernel_init=nn.initializers.orthogonal(jnp.sqrt(2.0)))(x)
            x = nn.relu(x)
        init = nn.initializers.orthogonal(self.out_scale)
        return nn.Dense(self.out_dim, kernel_init=init)(x)


def cost_from_outputs(z: Array, hover: float) -> tuple[Array, Array]:
    """Map the cost map's raw outputs to the MPC cost with the paper's sigmoid bounds.

    Args:
        z: Raw outputs with shape (T, 2 * 16): Hessian diagonal, then linear term, per stage.
        hover: Hover thrust command in N.

    Returns:
        Cost Hessian diagonal q with shape (T, 16) and linear term p with shape (T, 16).
    """
    z_q, z_p = z[:, :TAU_DIM], z[:, TAU_DIM:]
    cost_diag = Q_MIN + Q_RANGE * jax.nn.sigmoid(z_q)
    cost_lin = P_RANGE * (jax.nn.sigmoid(z_p) - 0.5)
    thrust_lin = -(Q_MIN + Q_RANGE * hover * jax.nn.sigmoid(z_p[:, THRUST_INDEX]))
    return cost_diag, cost_lin.at[:, THRUST_INDEX].set(thrust_lin)


class CostMap(nn.Module):
    """Maps an observation to the MPC's stage costs.

    Attributes:
        horizon: Number of MPC stages T.
        hover: Hover thrust command in N.
    """

    horizon: int
    hover: float

    @nn.compact
    def __call__(self, obs: Array) -> tuple[Array, Array]:
        """Evaluate the cost map for one observation.

        Args:
            obs: Normalized observation with shape (n_obs,).

        Returns:
            Cost Hessian diagonal and linear term, each with shape (T, 16).
        """
        z = MLP(2 * TAU_DIM * self.horizon, out_scale=0.01)(obs)
        return cost_from_outputs(z.reshape(self.horizon, 2 * TAU_DIM), self.hover)


def build_actor(
    mode: Mode, horizon: int, model: ModelParams, dt: float
) -> tuple[nn.Module, Callable[[dict, Array, Array], Array]]:
    """Build the actor network and its mean function.

    Args:
        mode: "mpc" for AC-MPC (cost map + MPC), "mlp" for AC-MLP (action output).
        horizon: Number of MPC stages T (unused for "mlp").
        model: Model parameters (dynamics and action limits).
        dt: MPC step length in s.

    Returns:
        The flax module (initialized with an observation) and `mean(params, obs, mpc_state)`,
        which returns the policy mean in normalized action space for one observation (n_obs,)
        and MPC state (12,).
    """
    if mode == "mpc":
        net = CostMap(horizon=horizon, hover=hover_thrust(model))

        def mean(params: dict, obs: Array, mpc_state: Array) -> Array:
            cost_diag, cost_lin = net.apply(params, obs)
            return normalize_action(solve(mpc_state, cost_diag, cost_lin, model, dt), model)

        return net, mean
    if mode == "mlp":
        net = MLP(N_INPUT, out_scale=0.01)

        def mean(params: dict, obs: Array, mpc_state: Array) -> Array:
            return net.apply(params, obs)

        return net, mean
    raise ValueError(f"Unknown actor mode: {mode}")


class Critic(nn.Module):
    """State-value function V(obs)."""

    @nn.compact
    def __call__(self, obs: Array) -> Array:
        """Evaluate the value of one observation.

        Args:
            obs: Normalized observation with shape (n_obs,).

        Returns:
            The value, a scalar.
        """
        return MLP(1, out_scale=1.0)(obs)[0]
