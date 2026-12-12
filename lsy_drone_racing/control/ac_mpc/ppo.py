"""PPO for AC-MPC and AC-MLP, in the style of PureJaxRL: rollout and update in one jitted function.

Settings follow the paper's Table II. The policy is a diagonal Gaussian in normalized action space
([-1, 1] by the env's action limits) with a state-independent log standard deviation; its mean
comes from `networks.build_actor`. Observations are normalized with running statistics, updated
at every env step. Episodes that hit the step limit are treated as terminal (no bootstrapping).

Additions to the paper's settings that keep the training from stalling:
- The log standard deviation has a lower bound, so that exploration does not die out before the
  first gates are found. The bound is lowered during training (`Schedule`).
- A gradient step that would move the policy too far from the one that collected the data (target
  KL) is halved until it fits; if it still does not, the rest of the update is skipped.
- Rewards are divided by the running standard deviation of the discounted return, as in
  Stable-Baselines3's `VecNormalize`.

With several trained drones (agents) per world, they all share the policy. The steps of agents
whose episode has ended while others in their world still race are masked out
(`Transition.active`): they count neither in the losses nor in the observation and reward
statistics.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, NamedTuple

import jax
import jax.numpy as jnp
import optax
from flax import struct

from lsy_drone_racing.control.ac_mpc.model import denormalize_action
from lsy_drone_racing.control.ac_mpc.networks import Critic

if TYPE_CHECKING:
    from collections.abc import Callable

    from jax import Array

    from lsy_drone_racing.control.ac_mpc.env import EnvState, StepInfo, TrainEnv
    from lsy_drone_racing.control.ac_mpc.model import ModelParams

OBS_CLIP = 10.0  # Normalized observations and rewards are clipped to this magnitude


@dataclass(frozen=True)
class PPOConfig:
    """PPO settings (paper, Table II)."""

    gamma: float = 0.98
    gae_lambda: float = 0.95
    n_steps: int = 250  # Env steps per world and update
    minibatch_size: int = 25_000
    n_epochs: int = 10
    clip: float = 0.2
    lr_start: float = 3e-4
    lr_end: float = 1e-5
    ent_coef: float = 0.001
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    init_log_std: float = -1.2
    # Lower bound of the log standard deviation, lowered linearly over the budget (not in the paper)
    min_log_std_start: float = -2.0
    min_log_std_end: float = -3.0
    target_kl: float = 0.02  # Gradient steps must keep the approximate KL below 1.5x this
    max_halvings: int = 5  # Halvings of a gradient step that overshoots the KL before giving up
    normalize_rewards: bool = True


class Schedule(NamedTuple):
    """Settings that change over the training budget."""

    lr: Array
    min_log_std: Array
    # Learning-rate factors of the parameter groups of `PPO`'s `groups` (warm starts only)
    actor_scale: Array = 1.0  # Actor and exploration noise
    kept_scale: Array = 1.0  # Additionally the actor's copied hidden layers


def schedule_at(frac: float, config: PPOConfig) -> Schedule:
    """Learning rate and lower bound of the log standard deviation at a fraction of the budget.

    Args:
        frac: Used fraction of the training budget in [0, 1].
        config: PPO settings with the start and end values.

    Returns:
        The linearly interpolated settings.
    """

    def interpolate(start: float, end: float) -> Array:
        return jnp.asarray(start + (end - start) * frac, dtype=jnp.float32)

    return Schedule(
        lr=interpolate(config.lr_start, config.lr_end),
        min_log_std=interpolate(config.min_log_std_start, config.min_log_std_end),
        actor_scale=jnp.asarray(1.0),
        kept_scale=jnp.asarray(1.0),
    )


class RunningStats(NamedTuple):
    """Running mean and variance of the observations (parallel Welford update)."""

    mean: Array
    var: Array
    count: Array

    @staticmethod
    def create(size: int) -> RunningStats:
        """Statistics of no data: mean 0, variance 1."""
        return RunningStats(jnp.zeros(size), jnp.ones(size), jnp.array(1e-4))

    def update(self, batch: Array, weight: Array | None = None) -> RunningStats:
        """Add a batch of observations with shape (n, size), optionally only the rows of weight 1.

        Args:
            batch: Observations with shape (n, size).
            weight: Optional 0/1 weights of the rows with shape (n,); all rows count without it.

        Returns:
            The updated statistics.
        """
        if weight is None:
            weight = jnp.ones(batch.shape[0])
        batch_mean = weighted_mean(batch, weight[:, None], axis=0)
        batch_var = weighted_mean((batch - batch_mean) ** 2, weight[:, None], axis=0)
        n = weight.sum()
        total = self.count + n
        delta = batch_mean - self.mean
        mean = self.mean + delta * n / total
        m2 = self.var * self.count + batch_var * n + delta**2 * self.count * n / total
        return RunningStats(mean, m2 / total, total)

    def normalize(self, x: Array) -> Array:
        """Normalize observations with shape (..., size)."""
        return jnp.clip((x - self.mean) / jnp.sqrt(self.var + 1e-8), -OBS_CLIP, OBS_CLIP)

    def scale(self, x: Array) -> Array:
        """Divide by the standard deviation, without removing the mean (for rewards)."""
        return jnp.clip(x / jnp.sqrt(self.var + 1e-8), -OBS_CLIP, OBS_CLIP)


class Episodes(NamedTuple):
    """Sums over the episodes that ended in one update, for logging.

    Gates, finishes and lap times only count the episodes that started at the track's start.
    """

    count: Array
    returns: Array
    crashed: Array
    missed: Array
    idle: Array
    outside: Array
    too_close: Array
    truncated: Array
    start_count: Array  # Episodes that started at the track's start
    start_finished: Array
    start_gates: Array
    start_finish_steps: Array  # Sum of the episode lengths of finished episodes


class Transition(NamedTuple):
    """One env step of all agents."""

    obs: Array  # Normalized observation (n_agents, n_obs)
    mpc_state: Array  # (n_agents, 12), or (n_agents, 13) for a rotor-drag MPC
    action: Array  # Sampled normalized action (n_agents, 4)
    log_prob: Array
    value: Array
    reward: Array
    done: Array
    active: Array  # 1 if the agent was racing in this step, else 0: the transition is ignored


@struct.dataclass
class TrainState:
    """Everything that changes during training."""

    params: dict  # {"actor": ..., "critic": ..., "log_std": (4,)}
    opt_state: optax.OptState
    obs_stats: RunningStats
    env_state: EnvState
    obs: Array  # Raw observations of the current env states (n_agents, n_obs)
    mpc_state: Array  # (n_agents, 12), or (n_agents, 13) for a rotor-drag MPC
    episode_return: Array  # Return of the running episodes (n_agents,)
    reward_stats: RunningStats  # Statistics of the discounted return, for reward scaling
    discounted_return: Array  # Discounted return of the running episodes (n_agents,)
    key: Array


def weighted_mean(x: Array, weight: Array, axis: int | None = None) -> Array:
    """Mean of x over the entries of weight 1 (0/1 weights); equals `x.mean(axis)` for all ones.

    Args:
        x: Values.
        weight: 0/1 weights, broadcastable to x.
        axis: Axis of the mean; all axes if None.

    Returns:
        The mean, 0 where all weights are 0.
    """
    weight = jnp.broadcast_to(weight, x.shape)
    return (x * weight).mean(axis) / jnp.maximum(weight.mean(axis), 1e-8)


def gaussian_log_prob(action: Array, mean: Array, log_std: Array) -> Array:
    """Log density of a diagonal Gaussian, summed over the last axis."""
    z = (action - mean) / jnp.exp(log_std)
    return jnp.sum(-0.5 * z**2 - log_std - 0.5 * jnp.log(2 * jnp.pi), axis=-1)


def bounded_log_std(params: dict, min_log_std: float) -> Array:
    """The policy's log standard deviation, bounded from below."""
    return jnp.maximum(params["log_std"], min_log_std)


def approx_kl(log_prob: Array, old_log_prob: Array, weight: Array | None = None) -> Array:
    """Approximate KL divergence of a new policy from the one that sampled the actions.

    Uses the low-variance estimator (r - 1) - log r with r = new / old probability.

    Args:
        log_prob: Log probabilities of the actions under the new policy with shape (n,).
        old_log_prob: Log probabilities of the actions under the sampling policy with shape (n,).
        weight: Optional 0/1 weights of the actions with shape (n,); all count without it.

    Returns:
        The mean estimate, a scalar.
    """
    log_ratio = log_prob - old_log_prob
    estimate = jnp.exp(log_ratio) - 1 - log_ratio
    return estimate.mean() if weight is None else weighted_mean(estimate, weight)


def gaussian_entropy(log_std: Array) -> Array:
    """Entropy of a diagonal Gaussian."""
    return jnp.sum(log_std + 0.5 * jnp.log(2 * jnp.pi * jnp.e))


def gae(transitions: Transition, last_value: Array, gamma: float, lam: float) -> Array:
    """Generalized advantage estimates of a rollout.

    Args:
        transitions: Rollout with leading time axis (n_steps, n_agents, ...).
        last_value: Value of the states after the last step with shape (n_agents,).
        gamma: Discount factor.
        lam: GAE lambda.

    Returns:
        The advantages with shape (n_steps, n_agents); those of inactive steps are meaningless.
    """

    def backward(carry: tuple[Array, Array], t: Transition) -> tuple[tuple, Array]:
        next_adv, next_value = carry
        not_done = 1.0 - t.done
        delta = t.reward + gamma * next_value * not_done - t.value
        adv = delta + gamma * lam * not_done * next_adv
        return (adv, t.value), adv

    init = (jnp.zeros_like(last_value), last_value)
    _, adv = jax.lax.scan(backward, init, transitions, reverse=True)
    return adv


class PPO:
    """PPO with a given actor mean function on a `TrainEnv`."""

    def __init__(
        self,
        env: TrainEnv,
        actor: Callable,
        actor_mean: Callable[[dict, Array, Array], Array],
        model: ModelParams,
        config: PPOConfig,
        groups: tuple[dict, dict] | None = None,
        own_width: int = 0,
    ):
        """Set up the networks, the optimizer and the jitted update.

        Args:
            env: Training environment.
            actor: The actor's flax module (for initialization).
            actor_mean: `mean(params, obs, mpc_state)` of the policy, see `networks.build_actor`.
            model: Model parameters (action limits).
            config: PPO settings.
            groups: Optional parameter groups (`warm_start.param_groups`): trees with the
                structure of the parameters, 1 for actor parameters and 1 for copied hidden
                layers, whose learning rates `Schedule.actor_scale` and `kept_scale` scale.
            own_width: Size of the critic's layer before its MLP (as the actor's; 0 for none).
        """
        batch = config.n_steps * env.n_agents
        if batch % config.minibatch_size:
            raise ValueError(f"n_steps * n_agents = {batch} is no multiple of the minibatch size")
        self.env = env
        self.config = config
        self.model = model
        self._actor = actor
        self._actor_mean = actor_mean
        self._critic = Critic(own_width)
        self._groups = groups
        # The learning rate is applied by hand, so that it can follow the wall-clock budget
        self.tx = optax.chain(
            optax.clip_by_global_norm(config.max_grad_norm), optax.scale_by_adam()
        )
        self.update = jax.jit(self._update)

    def init(self, key: Array) -> TrainState:
        """Initialize the networks and reset the env.

        Args:
            key: Random key.

        Returns:
            The initial training state.
        """
        env_state = self.env.reset()
        obs, mpc_state = self.env.observe(env_state)
        key, actor_key, critic_key = jax.random.split(key, 3)
        params = {
            "actor": self._actor.init(actor_key, obs[0]),
            "critic": self._critic.init(critic_key, obs[0]),
            "log_std": jnp.full(4, self.config.init_log_std),
        }
        return TrainState(
            params=params,
            opt_state=self.tx.init(params),
            obs_stats=RunningStats.create(obs.shape[-1]),
            env_state=env_state,
            obs=obs,
            mpc_state=mpc_state,
            episode_return=jnp.zeros(self.env.n_agents),
            reward_stats=RunningStats.create(1),
            discounted_return=jnp.zeros(self.env.n_agents),
            key=key,
        )

    def policy(self, params: dict, obs: Array, mpc_state: Array) -> tuple[Array, Array]:
        """Policy means and values of a batch of normalized observations.

        Args:
            params: Network parameters.
            obs: Normalized observations with shape (n, n_obs).
            mpc_state: MPC states with shape (n, 12).

        Returns:
            Means with shape (n, 4) and values with shape (n,).
        """
        mean = jax.vmap(self._actor_mean, in_axes=(None, 0, 0))(params["actor"], obs, mpc_state)
        value = jax.vmap(self._critic.apply, in_axes=(None, 0))(params["critic"], obs)
        return mean, value

    def _env_step(self, state: TrainState, _: None, min_log_std: Array) -> tuple[TrainState, tuple]:
        """Sample actions, step the env and record the transition."""
        active = self.env.active(state.env_state).astype(jnp.float32)
        stats = state.obs_stats.update(state.obs, active)
        obs = stats.normalize(state.obs)
        mean, value = self.policy(state.params, obs, state.mpc_state)
        key, noise_key = jax.random.split(state.key)
        action, log_prob = self._sample(state.params, mean, noise_key, min_log_std)
        transition = Transition(obs, state.mpc_state, action, log_prob, value, None, None, active)
        state, reward, ended, episodes = self._step_env(
            state.replace(obs_stats=stats, key=key), action, active
        )
        return state, (transition._replace(reward=reward, done=ended), episodes)

    def _sample(
        self, params: dict, mean: Array, key: Array, min_log_std: Array
    ) -> tuple[Array, Array]:
        """Sample normalized actions around the policy means and their log probabilities."""
        log_std = bounded_log_std(params, min_log_std)
        action = mean + jnp.exp(log_std) * jax.random.normal(key, mean.shape)
        return action, gaussian_log_prob(action, mean, log_std)

    def _step_env(
        self, state: TrainState, action: Array, active: Array
    ) -> tuple[TrainState, Array, Array, dict[str, Array]]:
        """Step the env with sampled actions and update the return statistics.

        Args:
            state: Training state before the step.
            action: Sampled normalized actions with shape (n_agents, 4).
            active: 1 for agents racing in this step, else 0, with shape (n_agents,).

        Returns:
            The state after the step, the (scaled) rewards, 1 for agents whose episode ended, and
            the sums over the ended episodes (`_episode_sums`).
        """
        env_action = denormalize_action(action, self.model)
        env_state, reward, info = self.env.step(state.env_state, env_action)
        next_obs, next_mpc_state = self.env.observe(env_state)
        episode_return = state.episode_return + reward
        ended = info.done.astype(jnp.float32)
        discounted_return = state.discounted_return * self.config.gamma + reward
        reward_stats = state.reward_stats.update(discounted_return[:, None], active)
        if self.config.normalize_rewards:
            reward = reward_stats.scale(reward[:, None])[:, 0]
        episodes = self._episode_sums(info, ended, episode_return)
        state = state.replace(
            env_state=env_state,
            obs=next_obs,
            mpc_state=next_mpc_state,
            episode_return=episode_return * (1.0 - ended),
            reward_stats=reward_stats,
            discounted_return=discounted_return * (1.0 - ended),
        )
        return state, reward, ended, episodes

    def _episode_sums(
        self, info: StepInfo, ended: Array, episode_return: Array
    ) -> dict[str, Array]:
        """Sums over the episodes that ended in a step, for logging (`Episodes`).

        Args:
            info: The agents' step outcome.
            ended: 1 for agents whose episode ended in the step, else 0.
            episode_return: Return of each agent's episode including the step.

        Returns:
            The sums by name.
        """
        start_ended = ended * info.from_start
        start_finished = info.finished & info.from_start
        return Episodes(
            count=ended.sum(),
            returns=(episode_return * ended).sum(),
            crashed=info.crashed.sum(),
            missed=info.missed.sum(),
            idle=info.idle.sum(),
            outside=info.outside.sum(),
            too_close=info.too_close.sum(),
            truncated=info.truncated.sum(),
            start_count=start_ended.sum(),
            start_finished=start_finished.sum(),
            start_gates=(info.gates_passed * start_ended).sum(),
            start_finish_steps=(info.steps * start_finished).sum(),
        )._asdict()

    def _evaluate(self, params: dict, t: Transition) -> tuple[Array, Array]:
        """Policy means and values of the recorded steps of a minibatch."""
        return self.policy(params, t.obs, t.mpc_state)

    def _loss(self, params: dict, batch: tuple, min_log_std: Array) -> tuple[Array, dict]:
        """PPO loss of a minibatch."""
        t, advantage, target = batch
        mean, value = self._evaluate(params, t)
        log_std = bounded_log_std(params, min_log_std)
        log_prob = gaussian_log_prob(t.action, mean, log_std)
        ratio = jnp.exp(log_prob - t.log_prob)
        adv_mean = weighted_mean(advantage, t.active)
        adv_std = jnp.sqrt(weighted_mean((advantage - adv_mean) ** 2, t.active))
        advantage = (advantage - adv_mean) / (adv_std + 1e-8)
        clipped = jnp.clip(ratio, 1 - self.config.clip, 1 + self.config.clip)
        actor_loss = -weighted_mean(jnp.minimum(ratio * advantage, clipped * advantage), t.active)
        value_loss = 0.5 * weighted_mean((value - target) ** 2, t.active)
        entropy = gaussian_entropy(log_std)
        loss = actor_loss + self.config.vf_coef * value_loss - self.config.ent_coef * entropy
        return loss, {
            "actor_loss": actor_loss,
            "value_loss": value_loss,
            "approx_kl": approx_kl(log_prob, t.log_prob, t.active),
        }

    def _policy_kl(self, params: dict, t: Transition, min_log_std: Array) -> Array:
        """Approximate KL between the policy that collected a minibatch and the given one."""
        mean, _ = self._evaluate(params, t)
        log_std = bounded_log_std(params, min_log_std)
        return approx_kl(gaussian_log_prob(t.action, mean, log_std), t.log_prob, t.active)

    def _minibatch_step(self, carry: tuple, batch: tuple) -> tuple[tuple, dict]:
        """One gradient step, halved while the policy would move too far (target KL).

        The KL is measured on the minibatch before and after its step. If the policy has already
        drifted too far before the step, or the step is still too large after `max_halvings`
        halvings, the step is undone and all further steps of the update are skipped.
        """
        params, opt_state, schedule, stopped = carry
        max_kl = 1.5 * self.config.target_kl
        grads, metrics = jax.grad(self._loss, has_aux=True)(params, batch, schedule.min_log_std)
        updates, new_opt_state = self.tx.update(grads, opt_state, params)

        def stepped(scale: Array) -> dict:
            step = jax.tree.map(lambda u: -scale * schedule.lr * u, updates)
            if self._groups is not None:

                def factor(is_actor: Array, is_kept: Array) -> Array:
                    actor = 1 + is_actor * (schedule.actor_scale - 1)
                    return actor * (1 + is_kept * (schedule.kept_scale - 1))

                step = jax.tree.map(lambda s, a, k: s * factor(a, k), step, *self._groups)
            return optax.apply_updates(params, step)

        def too_far(carry: tuple[Array, Array, Array]) -> Array:
            _, halvings, kl = carry
            return (kl > max_kl) & (halvings < self.config.max_halvings)

        def halve(carry: tuple[Array, Array, Array]) -> tuple[Array, Array, Array]:
            scale, halvings, _ = carry
            scale = scale / 2
            return (
                scale,
                halvings + 1,
                self._policy_kl(stepped(scale), batch[0], schedule.min_log_std),
            )

        one = jnp.array(1.0)
        first_kl = self._policy_kl(stepped(one), batch[0], schedule.min_log_std)
        scale, _, kl_after = jax.lax.while_loop(too_far, halve, (one, jnp.array(0), first_kl))
        stopped = stopped | (metrics["approx_kl"] > max_kl) | (kl_after > max_kl)

        def keep(old: Array, new: Array) -> Array:
            return jnp.where(stopped, old, new)

        params = jax.tree.map(keep, params, stepped(scale))
        opt_state = jax.tree.map(keep, opt_state, new_opt_state)
        accepted = 1.0 - stopped.astype(jnp.float32)
        metrics["grad_steps"] = accepted
        metrics["step_scale"] = scale * accepted
        return (params, opt_state, schedule, stopped), metrics

    def _epoch(self, carry: tuple, _: None) -> tuple[tuple, dict]:
        """One pass over the shuffled rollout in minibatches."""
        params, opt_state, schedule, stopped, key, batch = carry
        key, perm_key = jax.random.split(key)
        minibatches = self._minibatches(batch, perm_key)
        (params, opt_state, _, stopped), metrics = jax.lax.scan(
            self._minibatch_step, (params, opt_state, schedule, stopped), minibatches
        )
        return (params, opt_state, schedule, stopped, key, batch), metrics

    def _minibatches(self, batch: tuple, key: Array) -> tuple:
        """Shuffle the flat batch of transitions and split it into minibatches."""
        n = batch[1].shape[0]
        n_minibatches = n // self.config.minibatch_size
        perm = jax.random.permutation(key, n)
        return jax.tree.map(lambda x: x[perm].reshape(n_minibatches, -1, *x.shape[1:]), batch)

    def _last_value(self, state: TrainState) -> Array:
        """Values of the states after the rollout, with shape (n_agents,)."""
        _, value = self.policy(state.params, state.obs_stats.normalize(state.obs), state.mpc_state)
        return value

    def _training_batch(
        self, start: TrainState, transitions: Transition, advantage: Array, target: Array
    ) -> tuple:
        """The rollout as one flat batch of transitions (the time and agent axes merged).

        Args:
            start: Training state at the start of the rollout.
            transitions: Rollout with leading axes (n_steps, n_agents).
            advantage: Advantages with shape (n_steps, n_agents).
            target: Value targets with shape (n_steps, n_agents).

        Returns:
            The batch (transitions, advantage, target) with leading axis n_steps * n_agents.
        """

        def flatten(x: Array) -> Array:
            return x.reshape(-1, *x.shape[2:])

        return jax.tree.map(flatten, (transitions, advantage, target))

    def _update(self, state: TrainState, schedule: Schedule) -> tuple[TrainState, dict]:
        """Collect a rollout and train on it.

        Args:
            state: Training state.
            schedule: Learning rate and lower bound of the log standard deviation of this update.

        Returns:
            The new state and metrics (losses and sums over the episodes that ended).
        """
        cfg = self.config
        start = state
        state, (transitions, episodes) = jax.lax.scan(
            partial(self._env_step, min_log_std=schedule.min_log_std),
            state,
            None,
            length=cfg.n_steps,
        )
        last_value = self._last_value(state)
        advantage = gae(transitions, last_value, cfg.gamma, cfg.gae_lambda)
        target = advantage + transitions.value
        batch = self._training_batch(start, transitions, advantage, target)
        key, epoch_key = jax.random.split(state.key)
        carry = (state.params, state.opt_state, schedule, jnp.array(False), epoch_key, batch)
        (params, opt_state, *_), metrics = jax.lax.scan(
            self._epoch, carry, None, length=cfg.n_epochs
        )
        grad_steps = metrics["grad_steps"].sum()
        step_scale = metrics.pop("step_scale").sum() / jnp.maximum(grad_steps, 1.0)
        metrics = jax.tree.map(jnp.mean, metrics)
        metrics["grad_steps"] = grad_steps
        metrics["step_scale"] = step_scale  # Mean scale of the accepted steps
        metrics |= jax.tree.map(jnp.sum, episodes)
        # Scaled if rewards are normalized
        metrics["mean_reward"] = weighted_mean(transitions.reward, transitions.active)
        metrics["reward_std"] = jnp.sqrt(state.reward_stats.var[0])
        metrics["log_std"] = bounded_log_std(params, schedule.min_log_std).mean()
        return state.replace(params=params, opt_state=opt_state, key=key), metrics
