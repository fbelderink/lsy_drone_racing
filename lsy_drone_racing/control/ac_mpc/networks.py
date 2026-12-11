"""Actor and critic networks of AC-MPC and of the AC-MLP baseline.

AC-MPC's actor is the cost map followed by the differentiable MPC; AC-MLP's actor outputs the
normalized action directly. Both return the mean of the Gaussian exploration policy in normalized
action space ([-1, 1] by the env's action limits).

The recurrent variant for races against another drone adds an LSTM (`OpponentLSTM`) that reads the
other drone's state every step. Its output h is added through a linear layer (one for the actor,
one for the critic) to the first hidden layer's pre-activation of the single-drone networks, whose
parameter names stay those of `CostMap` and `Critic`, so trained weights carry over. Optionally
(`RecurrentArch.own_width`), the own observation first passes through a hidden layer of its own
("own") before that first hidden layer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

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
LSTM_WIDTH = 16  # Size of the opponent LSTM's hidden and cell state of checkpoints without one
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
        own_width: Size of a ReLU layer ("own") before the MLP; 0 for none.
    """

    horizon: int
    hover: float
    own_width: int = 0

    @nn.compact
    def __call__(self, obs: Array) -> tuple[Array, Array]:
        """Evaluate the cost map for one observation.

        Args:
            obs: Normalized observation with shape (n_obs,).

        Returns:
            Cost Hessian diagonal and linear term, each with shape (T, 16).
        """
        mlp = MLP(2 * TAU_DIM * self.horizon, out_scale=0.01, name="MLP_0")
        z = mlp(own_features(obs, self.own_width))
        return cost_from_outputs(z.reshape(self.horizon, 2 * TAU_DIM), self.hover)


def build_actor(
    mode: Mode,
    horizon: int,
    model: ModelParams,
    dt: float,
    own_width: int = 0,
    thrust_cap: float | None = None,
) -> tuple[nn.Module, Callable[[dict, Array, Array], Array]]:
    """Build the actor network and its mean function.

    Args:
        mode: "mpc" for AC-MPC (cost map + MPC), "mlp" for AC-MLP (action output).
        horizon: Number of MPC stages T (unused for "mlp").
        model: Model parameters (dynamics and action limits).
        dt: MPC step length in s.
        own_width: Size of the cost map's layer before its MLP ("mpc" only; 0 for none).
        thrust_cap: Fraction of the thrust limit that bounds the MPC's first input ("mpc" only;
            None for no bound), for a drone that cannot reach the full thrust.

    Returns:
        The flax module (initialized with an observation) and `mean(params, obs, mpc_state)`,
        which returns the policy mean in normalized action space for one observation (n_obs,)
        and MPC state (12,).

    Raises:
        ValueError: For an unknown mode, or an AC-MLP actor with an own layer or a thrust cap.
    """
    if mode == "mpc":
        net = CostMap(horizon=horizon, hover=hover_thrust(model), own_width=own_width)
        cap = None if thrust_cap is None else thrust_cap * float(model.action_high[3])

        def mean(params: dict, obs: Array, mpc_state: Array) -> Array:
            cost_diag, cost_lin = net.apply(params, obs)
            u = solve(mpc_state, cost_diag, cost_lin, model, dt, cap)
            return normalize_action(u, model)

        return net, mean
    if mode == "mlp":
        if own_width:
            raise ValueError("AC-MLP has no layer before its MLP")
        if thrust_cap is not None:
            raise ValueError("AC-MLP has no MPC to bound the thrust in")
        net = MLP(N_INPUT, out_scale=0.01)

        def mean(params: dict, obs: Array, mpc_state: Array) -> Array:
            return net.apply(params, obs)

        return net, mean
    raise ValueError(f"Unknown actor mode: {mode}")


class Critic(nn.Module):
    """State-value function V(obs).

    Attributes:
        own_width: Size of a ReLU layer ("own") before the MLP; 0 for none.
    """

    own_width: int = 0

    @nn.compact
    def __call__(self, obs: Array) -> Array:
        """Evaluate the value of one observation.

        Args:
            obs: Normalized observation with shape (n_obs,).

        Returns:
            The value, a scalar.
        """
        return MLP(1, out_scale=1.0, name="MLP_0")(own_features(obs, self.own_width))[0]


@dataclass(frozen=True)
class RecurrentArch:
    """Sizes of the recurrent policy's layers that differ between trained policies.

    Attributes:
        lstm_width: Size of the opponent LSTM's hidden and cell state.
        own_width: Size of the hidden layer between the own observation and the first hidden
            layer of actor and critic; 0 for none (the observation enters that layer directly).
    """

    lstm_width: int = LSTM_WIDTH
    own_width: int = 0

    @staticmethod
    def from_meta(meta: dict[str, Any]) -> RecurrentArch:
        """The sizes stored in a checkpoint's settings; checkpoints without them have the defaults.

        Args:
            meta: The checkpoint's settings.

        Returns:
            The sizes.
        """
        return RecurrentArch(meta.get("lstm_width", LSTM_WIDTH), meta.get("own_width", 0))

    def to_meta(self) -> dict[str, int]:
        """The sizes as checkpoint settings."""
        return {"lstm_width": self.lstm_width, "own_width": self.own_width}


class OpponentLSTM(nn.Module):
    """LSTM cell over the other drone's state, shared by the recurrent actor and critic.

    Attributes:
        width: Size of the hidden and cell state.
    """

    width: int = LSTM_WIDTH

    @nn.compact
    def __call__(self, carry: tuple[Array, Array], x: Array) -> tuple[tuple[Array, Array], Array]:
        """Advance the LSTM by one step.

        Args:
            carry: Cell and hidden state (c, h), each with shape (..., width).
            x: Normalized opponent input with shape (..., N_OPP_OBS).

        Returns:
            The new carry and the output h with shape (..., width).
        """
        return nn.OptimizedLSTMCell(self.width)(carry, x)


def zero_carry(batch_shape: tuple[int, ...] = (), width: int = LSTM_WIDTH) -> tuple[Array, Array]:
    """The LSTM state at the start of an episode: cell and hidden state all zero.

    Args:
        batch_shape: Leading shape of the carry.
        width: Size of the LSTM's state.

    Returns:
        The carry (c, h), each with shape (*batch_shape, width).
    """
    zeros = jnp.zeros((*batch_shape, width))
    return zeros, zeros


def opponent_layer() -> nn.Dense:
    """Linear layer from the LSTM output to the first hidden layer of an actor or critic."""
    return nn.Dense(HIDDEN[0], use_bias=False, kernel_init=HIDDEN_INIT, name="opponent")


def own_features(obs: Array, width: int) -> Array:
    """The own observation as it enters the first hidden layer of a recurrent actor or critic.

    Call inside a compact module: with `width` > 0, it adds the module's ReLU layer "own".

    Args:
        obs: Normalized observation with shape (n_obs,).
        width: Size of the own layer; 0 for none (the observation is returned unchanged).

    Returns:
        The features with shape (width,), or the observation.
    """
    if width == 0:
        return obs
    return nn.relu(nn.Dense(width, kernel_init=HIDDEN_INIT, name="own")(obs))


class RecurrentCostMap(nn.Module):
    """`CostMap` whose first hidden layer also gets the opponent LSTM's output.

    Attributes:
        horizon: Number of MPC stages T.
        hover: Hover thrust command in N.
        own_width: Size of the own observation's layer, see `RecurrentArch`.
    """

    horizon: int
    hover: float
    own_width: int = 0

    @nn.compact
    def __call__(self, obs: Array, h: Array) -> tuple[Array, Array]:
        """Evaluate the cost map for one observation.

        Args:
            obs: Normalized observation with shape (n_obs,).
            h: Masked LSTM output with shape (lstm_width,); zero without an opponent.

        Returns:
            Cost Hessian diagonal and linear term, each with shape (T, 16).
        """
        mlp = MLP(2 * TAU_DIM * self.horizon, out_scale=0.01, name="MLP_0")
        z = mlp(own_features(obs, self.own_width), opponent_layer()(h))
        return cost_from_outputs(z.reshape(self.horizon, 2 * TAU_DIM), self.hover)


class RecurrentCritic(nn.Module):
    """`Critic` whose first hidden layer also gets the opponent LSTM's output.

    Attributes:
        own_width: Size of the own observation's layer, see `RecurrentArch`.
    """

    own_width: int = 0

    @nn.compact
    def __call__(self, obs: Array, h: Array) -> Array:
        """Evaluate the value of one observation.

        Args:
            obs: Normalized observation with shape (n_obs,).
            h: Masked LSTM output with shape (lstm_width,); zero without an opponent.

        Returns:
            The value, a scalar.
        """
        mlp = MLP(1, out_scale=1.0, name="MLP_0")
        return mlp(own_features(obs, self.own_width), opponent_layer()(h))[0]


def build_recurrent_actor(
    horizon: int, model: ModelParams, dt: float, own_width: int = 0
) -> tuple[nn.Module, Callable[[dict, Array, Array, Array], Array]]:
    """Build the recurrent AC-MPC actor and its mean function.

    Args:
        horizon: Number of MPC stages T.
        model: Model parameters (dynamics and action limits).
        dt: MPC step length in s.
        own_width: Size of the own observation's layer, see `RecurrentArch`.

    Returns:
        The flax module (initialized with an observation and an LSTM output) and
        `mean(params, obs, h, mpc_state)`, which returns the policy mean in normalized action
        space for one observation (n_obs,), masked LSTM output (lstm_width,) and MPC state (12,).
    """
    net = RecurrentCostMap(horizon=horizon, hover=hover_thrust(model), own_width=own_width)

    def mean(params: dict, obs: Array, h: Array, mpc_state: Array) -> Array:
        cost_diag, cost_lin = net.apply(params, obs, h)
        return normalize_action(solve(mpc_state, cost_diag, cost_lin, model, dt), model)

    return net, mean
