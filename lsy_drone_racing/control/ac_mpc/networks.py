"""Actor and critic networks of AC-MPC and of the AC-MLP baseline.

AC-MPC's actor is the cost map followed by the differentiable MPC; AC-MLP's actor outputs the
normalized action directly. Both return the mean of the Gaussian exploration policy in normalized
action space ([-1, 1] by the env's action limits).

The recurrent variant for races against another drone adds an opponent network (`OpponentNet`: an
MLP layer, or a plain RNN, GRU or LSTM cell) that reads the other drone's state every step. The
actor and the critic each have their own. Its output h is added through a linear layer to the first
hidden layer's pre-activation of the single-drone networks, whose parameter names stay those of
`CostMap` and `Critic`, so trained weights carry over. Optionally (`RecurrentArch.own_width`), the
own observation first passes through a hidden layer of its own ("own") before that first hidden
layer.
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

Carry = Any  # State of an opponent network (a pytree of arrays), see `initial_carry`

HIDDEN = (256, 256)
HIDDEN_INIT = nn.initializers.orthogonal(jnp.sqrt(2.0))
LSTM_WIDTH = 16  # Opponent network width of checkpoints that do not store one
# Bounds of the cost map (paper, Sec. III-G, and the public AC-MPC code): Q in [Q_MIN, Q_MIN +
# Q_RANGE], linear terms in [-P_RANGE / 2, P_RANGE / 2]. The thrust's linear term is negative and
# scaled with the hover thrust, so that the network's initial output (sigmoid 0.5) asks for hover.
Q_MIN = 0.1
Q_RANGE = 1e5
P_RANGE = 1e5
THRUST_INDEX = N_STATE + 3  # Index of the thrust command in tau = [x, u]
TAU_DIM = N_STATE + N_INPUT

Mode = Literal["mpc", "mlp"]
OpponentKind = Literal["mlp", "rnn", "gru", "lstm"]
OPPONENT_KINDS = ("mlp", "rnn", "gru", "lstm")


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
        and MPC state (12,), or (13,) with the delayed thrust estimate.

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
    """Layers of the recurrent policy that differ between trained policies.

    Attributes:
        kind: Opponent network, see `OpponentNet`.
        width: Size of the opponent network's output (and state).
        own_width: Size of the hidden layer between the own observation and the first hidden
            layer of actor and critic; 0 for none (the observation enters that layer directly).
    """

    kind: OpponentKind = "lstm"
    width: int = LSTM_WIDTH
    own_width: int = 0

    def __post_init__(self):
        """Check the opponent network's kind.

        Raises:
            ValueError: If the kind is unknown.
        """
        if self.kind not in OPPONENT_KINDS:
            raise ValueError(f"Unknown opponent network {self.kind}, use one of {OPPONENT_KINDS}")

    @staticmethod
    def from_meta(meta: dict[str, Any]) -> RecurrentArch:
        """The layers stored in a checkpoint's settings; the first policies had an LSTM-16.

        Args:
            meta: The checkpoint's settings.

        Returns:
            The layers.
        """
        width = meta.get("opponent_width", meta.get("lstm_width", LSTM_WIDTH))
        return RecurrentArch(meta.get("opponent_net", "lstm"), width, meta.get("own_width", 0))

    def to_meta(self) -> dict[str, Any]:
        """The layers as checkpoint settings."""
        return {
            "opponent_net": self.kind,
            "opponent_width": self.width,
            "own_width": self.own_width,
        }


class OpponentNet(nn.Module):
    """Network over the other drone's state, one step at a time.

    "mlp" is one ReLU layer without memory (its carry is empty); "rnn" (tanh), "gru" and "lstm"
    are recurrent cells whose output is their hidden state.

    Attributes:
        kind: The network.
        width: Size of the output (and of the hidden and cell state).
    """

    kind: OpponentKind = "lstm"
    width: int = LSTM_WIDTH

    @nn.compact
    def __call__(self, carry: Carry, x: Array) -> tuple[Carry, Array]:
        """Advance the network by one step.

        Args:
            carry: State after the previous step, see `initial_carry`.
            x: Normalized opponent input with shape (..., N_OPP_OBS).

        Returns:
            The new carry and the output h with shape (..., width).
        """
        if self.kind == "mlp":
            return carry, nn.relu(nn.Dense(self.width, kernel_init=HIDDEN_INIT)(x))
        cell = {"rnn": nn.SimpleCell, "gru": nn.GRUCell, "lstm": nn.OptimizedLSTMCell}[self.kind]
        return cell(self.width)(carry, x)


def initial_carry(arch: RecurrentArch, batch_shape: tuple[int, ...] = ()) -> Carry:
    """The opponent network's state at the start of an episode: all zero.

    Args:
        arch: The layers.
        batch_shape: Leading shape of the carry.

    Returns:
        An empty array (n, 0) for "mlp", the hidden state for "rnn" and "gru", and the cell and
        hidden state (c, h) for "lstm", each with shape (*batch_shape, width).
    """
    if arch.kind == "mlp":
        return jnp.zeros((*batch_shape, 0))
    zeros = jnp.zeros((*batch_shape, arch.width))
    return (zeros, zeros) if arch.kind == "lstm" else zeros


def opponent_layer() -> nn.Dense:
    """Linear layer from the opponent network's output to the first hidden layer."""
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
    """`CostMap` whose first hidden layer also gets the opponent network's output.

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
            h: Masked opponent network output with shape (width,); zero without an opponent.

        Returns:
            Cost Hessian diagonal and linear term, each with shape (T, 16).
        """
        mlp = MLP(2 * TAU_DIM * self.horizon, out_scale=0.01, name="MLP_0")
        z = mlp(own_features(obs, self.own_width), opponent_layer()(h))
        return cost_from_outputs(z.reshape(self.horizon, 2 * TAU_DIM), self.hover)


class RecurrentCritic(nn.Module):
    """`Critic` whose first hidden layer also gets the opponent network's output.

    Attributes:
        own_width: Size of the own observation's layer, see `RecurrentArch`.
    """

    own_width: int = 0

    @nn.compact
    def __call__(self, obs: Array, h: Array) -> Array:
        """Evaluate the value of one observation.

        Args:
            obs: Normalized observation with shape (n_obs,).
            h: Masked opponent network output with shape (width,); zero without an opponent.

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
        The flax module (initialized with an observation and an opponent network output) and
        `mean(params, obs, h, mpc_state)`, which returns the policy mean in normalized action
        space for one observation (n_obs,), masked opponent network output (width,) and MPC
        state (12,).
    """
    net = RecurrentCostMap(horizon=horizon, hover=hover_thrust(model), own_width=own_width)

    def mean(params: dict, obs: Array, h: Array, mpc_state: Array) -> Array:
        cost_diag, cost_lin = net.apply(params, obs, h)
        return normalize_action(solve(mpc_state, cost_diag, cost_lin, model, dt), model)

    return net, mean
