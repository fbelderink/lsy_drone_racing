"""PPO for the recurrent AC-MPC policy with opponent networks (`networks.OpponentNet`).

Every step, the actor's and the critic's opponent network read what the agent sees of the other
drone of its world (`TrainEnv.observe_opponents`); each one's output, set to zero once the other
drone is out of the race, enters the first hidden layer of its actor or critic. The networks' state
starts at zero with every episode, and they step on the first observation before the first action.

The episode sums for logging add, per role of drone 1 (`env.ROLE_NAMES`), the episodes from the
track's start, their wins and collisions, and the other drone's crashes that the agent outlasted.

Unlike `ppo.PPO`, minibatches hold whole sequences: the rollout's 250 steps of a set of agents. The
loss replays the opponent networks over each sequence from their state at the start of the rollout
(no gradient flows into that state) and backpropagates through all its steps.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import jax
import jax.numpy as jnp
from flax import struct

from lsy_drone_racing.control.ac_mpc.env import FIXED_OPPONENT, ROLE_NAMES
from lsy_drone_racing.control.ac_mpc.networks import (
    OpponentNet,
    RecurrentArch,
    RecurrentCritic,
    initial_carry,
)
from lsy_drone_racing.control.ac_mpc.opponent_obs import N_OPP_OBS
from lsy_drone_racing.control.ac_mpc.ppo import PPO, RunningStats, TrainState

if TYPE_CHECKING:
    from collections.abc import Callable

    from jax import Array

    from lsy_drone_racing.control.ac_mpc.env import StepInfo, TrainEnv
    from lsy_drone_racing.control.ac_mpc.model import ModelParams
    from lsy_drone_racing.control.ac_mpc.ppo import PPOConfig

# States of the actor's and the critic's opponent network {"actor", "critic"}, each with a leading
# agent axis (`networks.initial_carry`)
Carry = dict
NETS = ("actor", "critic")


class RecurrentTransition(NamedTuple):
    """One env step of all agents, with what they saw of the other drone."""

    obs: Array  # Normalized observation (n_agents, n_obs)
    mpc_state: Array  # (n_agents, 12)
    action: Array  # Sampled normalized action (n_agents, 4)
    log_prob: Array
    value: Array
    reward: Array
    done: Array
    active: Array  # 1 if the agent was racing in this step, else 0: the transition is ignored
    opp_obs: Array  # Normalized opponent input (n_agents, N_OPP_OBS)
    opp_active: Array  # 1 if the other drone was racing, else 0: the opponent output is masked
    episode_start: Array  # Whether the agent's episode started with this step: state reset


class Sequences(NamedTuple):
    """Rollout sequences of a set of agents: the steps and the opponent states at their start."""

    steps: RecurrentTransition  # Leading axes (n_steps, n_agents)
    start_carry: Carry  # Leading axis n_agents

    @property
    def action(self) -> Array:
        """Sampled normalized actions with shape (n_steps, n_agents, 4)."""
        return self.steps.action

    @property
    def log_prob(self) -> Array:
        """Log probabilities of the sampled actions with shape (n_steps, n_agents)."""
        return self.steps.log_prob

    @property
    def active(self) -> Array:
        """1 for steps in which the agent raced, else 0, with shape (n_steps, n_agents)."""
        return self.steps.active


@struct.dataclass
class RecurrentTrainState(TrainState):
    """`TrainState` with the agents' opponent network states and the opponent input statistics."""

    opponent_carry: Carry  # Opponent network states after the last step
    opp_stats: RunningStats


def reset_carry(carry: Carry, episode_start: Array) -> Carry:
    """Set the opponent network state of agents whose episode starts to zero.

    Args:
        carry: Opponent network states, each array with a leading axis n.
        episode_start: Whether each agent's episode starts with shape (n,).

    Returns:
        The states.
    """
    return jax.tree.map(lambda x: jnp.where(episode_start[:, None], 0.0, x), carry)


class RecurrentPPO(PPO):
    """PPO with the recurrent AC-MPC actor and critic on a two-drone `TrainEnv`."""

    def __init__(
        self,
        env: TrainEnv,
        actor: Callable,
        actor_mean: Callable[[dict, Array, Array, Array], Array],
        model: ModelParams,
        config: PPOConfig,
        groups: tuple[dict, dict] | None = None,
        arch: RecurrentArch = RecurrentArch(),  # noqa: B008, immutable
    ):
        """Set up the networks, the optimizer and the jitted update.

        Args:
            env: Training environment with two drones per world.
            actor: The actor's flax module (`networks.RecurrentCostMap`, built with `arch`).
            actor_mean: `mean(params, obs, h, mpc_state)`, see `networks.build_recurrent_actor`.
            model: Model parameters (action limits).
            config: PPO settings; the minibatch size must be a multiple of the rollout length.
            groups: Optional parameter groups for separate learning rates (see `ppo.PPO`).
            arch: The opponent network and the size of the critic's own layer.

        Raises:
            ValueError: If the minibatch size is no multiple of the rollout length (or `ppo.PPO`'s
                check fails).
        """
        super().__init__(env, actor, actor_mean, model, config, groups)
        if config.minibatch_size % config.n_steps:
            raise ValueError(f"Minibatch size {config.minibatch_size} holds no whole sequences")
        self.arch = arch
        self._critic = RecurrentCritic(arch.own_width)
        self._opponent = OpponentNet(arch.kind, arch.width)

    def init(self, key: Array) -> RecurrentTrainState:
        """Initialize the networks and reset the env.

        Args:
            key: Random key.

        Returns:
            The initial training state, with all opponent network states zero.
        """
        env_state = self.env.reset()
        obs, mpc_state = self.env.observe(env_state)
        key, actor_key, critic_key, *opp_keys = jax.random.split(key, 5)
        h = jnp.zeros(self.arch.width)
        start = initial_carry(self.arch)
        params = {
            "actor": self._actor.init(actor_key, obs[0], h),
            "critic": self._critic.init(critic_key, obs[0], h),
            "opponent": {
                net: self._opponent.init(k, start, jnp.zeros(N_OPP_OBS))
                for net, k in zip(NETS, opp_keys, strict=True)
            },
            "log_std": jnp.full(4, self.config.init_log_std),
        }
        n_agents = self.env.n_agents
        return RecurrentTrainState(
            params=params,
            opt_state=self.tx.init(params),
            obs_stats=RunningStats.create(obs.shape[-1]),
            env_state=env_state,
            obs=obs,
            mpc_state=mpc_state,
            episode_return=jnp.zeros(n_agents),
            reward_stats=RunningStats.create(1),
            discounted_return=jnp.zeros(n_agents),
            key=key,
            opponent_carry=self.initial_carry(n_agents),
            opp_stats=RunningStats.create(N_OPP_OBS),
        )

    def initial_carry(self, n: int) -> Carry:
        """Zero states of both opponent networks of n agents."""
        return {net: initial_carry(self.arch, (n,)) for net in NETS}

    def opponent_step(
        self, params: dict, carry: Carry, episode_start: Array, opp_obs: Array, opp_active: Array
    ) -> tuple[Carry, dict[str, Array]]:
        """Advance the opponent networks of a batch of agents by one step.

        Args:
            params: Network parameters.
            carry: Opponent network states after the previous step.
            episode_start: Whether each agent's episode starts with this step with shape (n,).
            opp_obs: Normalized opponent inputs with shape (n, N_OPP_OBS).
            opp_active: 1 where the other drone is racing, else 0, with shape (n,).

        Returns:
            The new states and the masked outputs {"actor", "critic"}, each with shape (n, width).
        """
        carry = reset_carry(carry, episode_start)
        new_carry, h = {}, {}
        for net in NETS:
            new_carry[net], out = self._opponent.apply(params["opponent"][net], carry[net], opp_obs)
            h[net] = out * opp_active[:, None]
        return new_carry, h

    def recurrent_policy(
        self, params: dict, obs: Array, h: dict[str, Array], mpc_state: Array
    ) -> tuple[Array, Array]:
        """Policy means and values of a batch of normalized observations.

        Args:
            params: Network parameters.
            obs: Normalized observations with shape (n, n_obs).
            h: Masked opponent network outputs {"actor", "critic"}, each with shape (n, width).
            mpc_state: MPC states with shape (n, 12).

        Returns:
            Means with shape (n, 4) and values with shape (n,).
        """
        mean = jax.vmap(self._actor_mean, in_axes=(None, 0, 0, 0))(
            params["actor"], obs, h["actor"], mpc_state
        )
        critic = jax.vmap(self._critic.apply, in_axes=(None, 0, 0))
        return mean, critic(params["critic"], obs, h["critic"])

    def _observe_opponents(
        self, state: RecurrentTrainState, opp_stats: RunningStats
    ) -> tuple[Array, Array, Array]:
        """Normalized opponent inputs, 1 where the other drone races, and episode starts."""
        opp_obs, opp_racing, episode_start = self.env.observe_opponents(state.env_state)
        return opp_stats.normalize(opp_obs), opp_racing.astype(jnp.float32), episode_start

    def _env_step(
        self, state: RecurrentTrainState, _: None, min_log_std: Array
    ) -> tuple[RecurrentTrainState, tuple]:
        """Step the opponent networks, sample actions, step the env and record the transition."""
        active = self.env.active(state.env_state).astype(jnp.float32)
        opp_raw, opp_racing, episode_start = self.env.observe_opponents(state.env_state)
        opp_active = opp_racing.astype(jnp.float32)
        stats = state.obs_stats.update(state.obs, active)
        opp_stats = state.opp_stats.update(opp_raw, active * opp_active)
        obs = stats.normalize(state.obs)
        opp_obs = opp_stats.normalize(opp_raw)
        carry, h = self.opponent_step(
            state.params, state.opponent_carry, episode_start, opp_obs, opp_active
        )
        mean, value = self.recurrent_policy(state.params, obs, h, state.mpc_state)
        key, noise_key = jax.random.split(state.key)
        action, log_prob = self._sample(state.params, mean, noise_key, min_log_std)
        transition = RecurrentTransition(
            obs,
            state.mpc_state,
            action,
            log_prob,
            value,
            None,
            None,
            active,
            opp_obs,
            opp_active,
            episode_start,
        )
        state = state.replace(obs_stats=stats, opp_stats=opp_stats, opponent_carry=carry, key=key)
        state, reward, ended, episodes = self._step_env(state, action, active)
        return state, (transition._replace(reward=reward, done=ended), episodes)

    def _episode_sums(
        self, info: StepInfo, ended: Array, episode_return: Array
    ) -> dict[str, Array]:
        """`ppo.PPO`'s sums, and those of the races from the track's start by opponent."""
        sums = super()._episode_sums(info, ended, episode_return)
        for role, name in enumerate(ROLE_NAMES):
            in_role = info.from_start & (info.role == role)
            sums[f"{name}_count"] = (ended * in_role).sum()
            sums[f"{name}_won"] = (info.won & in_role).sum()
            sums[f"{name}_collided"] = (info.collided & in_role).sum()
            sums[f"{name}_opponent_crashed"] = (info.opponent_crashed & in_role).sum()
        for i in range(len(self.env.fixed_opponents)):
            against = info.from_start & (info.role == FIXED_OPPONENT) & (info.fixed_index == i)
            sums[f"fixed{i}_count"] = (ended * against).sum()
            sums[f"fixed{i}_won"] = (info.won & against).sum()
        return sums

    def _evaluate(self, params: dict, seqs: Sequences) -> tuple[Array, Array]:
        """Replay the opponent networks over the sequences; means and values of all their steps.

        Args:
            params: Network parameters.
            seqs: Sequences with leading axes (n_steps, n).

        Returns:
            Means with shape (n_steps, n, 4) and values with shape (n_steps, n).
        """

        def step(carry: Carry, t: RecurrentTransition) -> tuple[Carry, tuple[Array, Array]]:
            carry, h = self.opponent_step(params, carry, t.episode_start, t.opp_obs, t.opp_active)
            return carry, self.recurrent_policy(params, t.obs, h, t.mpc_state)

        _, (mean, value) = jax.lax.scan(step, seqs.start_carry, seqs.steps)
        return mean, value

    def _last_value(self, state: RecurrentTrainState) -> Array:
        """Values of the states after the rollout, with shape (n_agents,)."""
        opp_obs, opp_active, episode_start = self._observe_opponents(state, state.opp_stats)
        _, h = self.opponent_step(
            state.params, state.opponent_carry, episode_start, opp_obs, opp_active
        )
        obs = state.obs_stats.normalize(state.obs)
        _, value = self.recurrent_policy(state.params, obs, h, state.mpc_state)
        return value

    def _training_batch(
        self,
        start: RecurrentTrainState,
        transitions: RecurrentTransition,
        advantage: Array,
        target: Array,
    ) -> tuple:
        """The rollout as sequences, time-major, with the opponent states at the rollout's start."""
        return Sequences(transitions, start.opponent_carry), advantage, target

    def _minibatches(self, batch: tuple, key: Array) -> tuple:
        """Shuffle the agents and split them into minibatches of whole sequences.

        Args:
            batch: Sequences, advantages and targets with leading axes (n_steps, n_agents).
            key: Random key of the shuffle.

        Returns:
            The batch with a leading minibatch axis: (n_minibatches, n_steps, agents, ...) for the
            steps, advantages and targets, (n_minibatches, agents, ...) for the opponent states.
        """
        seqs, advantage, target = batch
        n_agents = advantage.shape[1]
        per_minibatch = self.config.minibatch_size // self.config.n_steps
        n_minibatches = n_agents // per_minibatch
        perm = jax.random.permutation(key, n_agents)

        def split_time_major(x: Array) -> Array:
            x = x[:, perm].reshape(x.shape[0], n_minibatches, per_minibatch, *x.shape[2:])
            return jnp.swapaxes(x, 0, 1)

        def split_agent_major(x: Array) -> Array:
            return x[perm].reshape(n_minibatches, per_minibatch, *x.shape[1:])

        steps = jax.tree.map(split_time_major, seqs.steps)
        start_carry = jax.tree.map(split_agent_major, seqs.start_carry)
        return (
            Sequences(steps, start_carry),
            split_time_major(advantage),
            split_time_major(target),
        )
