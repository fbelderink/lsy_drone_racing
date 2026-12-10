"""Actor and critic networks of AC-MPC and of the AC-MLP baseline.

AC-MPC's actor is the cost map followed by the differentiable MPC; AC-MLP's actor outputs the
normalized action directly. Both return the mean of the Gaussian exploration policy in normalized
action space ([-1, 1] by the env's action limits).

The recurrent variant for races against another drone adds an LSTM (`OpponentLSTM`) that reads the
other drone's state every step. Its output h is added through a linear layer (one for the actor,
one for the critic) to the first hidden layer's pre-activation of the single-drone networks, whose
parameter names stay those of `CostMap` and `Critic`, so trained weights carry over.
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
HIDDEN_INIT = nn.initializers.orthogonal(jnp.sqrt(2.0))
LSTM_WIDTH = 16  # Size of the opponent LSTM's hidden and cell state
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
    def __call__(self, x: Array, extra: Array | None = None) -> Array:
        """Evaluate the network.

        Args:
            x: Input with shape (..., n_in).
            extra: Optional term added to the first hidden layer before its activation, with
                shape (..., hidden[0]).

        Returns:
            Output with shape (..., out_dim).
        """
        for i, width in enumerate(self.hidden):
            x = nn.Dense(width, kernel_init=HIDDEN_INIT)(x)
            if i == 0 and extra is not None:
                x = x + extra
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


class OpponentLSTM(nn.Module):
    """LSTM cell over the other drone's state, shared by the recurrent actor and critic."""

    @nn.compact
    def __call__(self, carry: tuple[Array, Array], x: Array) -> tuple[tuple[Array, Array], Array]:
        """Advance the LSTM by one step.

        Args:
            carry: Cell and hidden state (c, h), each with shape (..., LSTM_WIDTH).
            x: Normalized opponent input with shape (..., N_OPP_OBS).

        Returns:
            The new carry and the output h with shape (..., LSTM_WIDTH).
        """
        return nn.OptimizedLSTMCell(LSTM_WIDTH)(carry, x)


def zero_carry(batch_shape: tuple[int, ...] = ()) -> tuple[Array, Array]:
    """The LSTM state at the start of an episode: cell and hidden state all zero.

    Args:
        batch_shape: Leading shape of the carry.

    Returns:
        The carry (c, h), each with shape (*batch_shape, LSTM_WIDTH).
    """
    zeros = jnp.zeros((*batch_shape, LSTM_WIDTH))
    return zeros, zeros


def opponent_layer() -> nn.Dense:
    """Linear layer from the LSTM output to the first hidden layer of an actor or critic."""
    return nn.Dense(HIDDEN[0], use_bias=False, kernel_init=HIDDEN_INIT, name="opponent")


class RecurrentCostMap(nn.Module):
    """`CostMap` whose first hidden layer also gets the opponent LSTM's output.

    Attributes:
        horizon: Number of MPC stages T.
        hover: Hover thrust command in N.
    """

    horizon: int
    hover: float

    @nn.compact
    def __call__(self, obs: Array, h: Array) -> tuple[Array, Array]:
        """Evaluate the cost map for one observation.

        Args:
            obs: Normalized observation with shape (n_obs,).
            h: Masked LSTM output with shape (LSTM_WIDTH,); zero without an opponent.

        Returns:
            Cost Hessian diagonal and linear term, each with shape (T, 16).
        """
        mlp = MLP(2 * TAU_DIM * self.horizon, out_scale=0.01, name="MLP_0")
        z = mlp(obs, opponent_layer()(h))
        return cost_from_outputs(z.reshape(self.horizon, 2 * TAU_DIM), self.hover)


class RecurrentCritic(nn.Module):
    """`Critic` whose first hidden layer also gets the opponent LSTM's output."""

    @nn.compact
    def __call__(self, obs: Array, h: Array) -> Array:
        """Evaluate the value of one observation.

        Args:
            obs: Normalized observation with shape (n_obs,).
            h: Masked LSTM output with shape (LSTM_WIDTH,); zero without an opponent.

        Returns:
            The value, a scalar.
        """
        return MLP(1, out_scale=1.0, name="MLP_0")(obs, opponent_layer()(h))[0]


def build_recurrent_actor(
    horizon: int, model: ModelParams, dt: float
) -> tuple[nn.Module, Callable[[dict, Array, Array, Array], Array]]:
    """Build the recurrent AC-MPC actor and its mean function.

    Args:
        horizon: Number of MPC stages T.
        model: Model parameters (dynamics and action limits).
        dt: MPC step length in s.

    Returns:
        The flax module (initialized with an observation and an LSTM output) and
        `mean(params, obs, h, mpc_state)`, which returns the policy mean in normalized action
        space for one observation (n_obs,), masked LSTM output (LSTM_WIDTH,) and MPC state (12,).
    """
    net = RecurrentCostMap(horizon=horizon, hover=hover_thrust(model))

    def mean(params: dict, obs: Array, h: Array, mpc_state: Array) -> Array:
        cost_diag, cost_lin = net.apply(params, obs, h)
        return normalize_action(solve(mpc_state, cost_diag, cost_lin, model, dt), model)

    return net, mean
