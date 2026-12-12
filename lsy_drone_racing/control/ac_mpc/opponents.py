"""Opponents: drones of the training env that a fixed controller flies instead of the policy.

Two kinds share the interface `actions(obs, new_episode, racing)`, which `TrainEnv.step` calls once
per step for all worlds:

- `JaxOpponent`: a pure JAX function, compiled into the rollout. Fast; e.g. a trained policy
  (`policy_opponent`).
- `ControllerOpponent`: any controller file for multi-drone races in `control/` (as in
  `scripts/multi_sim.py`, e.g. `attitude_mppi_mpcc_pp_spline_tuned_multi.py`), one instance per
  world and drone, run in Python through `jax.experimental.io_callback`. Each step calls all
  instances one after the other, so it is slow: train with few worlds.

`RecurrentOpponent` flies drone 1 with a trained recurrent policy (`ppo_recurrent.py`) against drone
0. Its network states are part of the env state, so it has its own interface; `TrainEnv` uses it as
one of the roles of an opponent mix.

Opponent drones follow the same rules as the trained drones: a crash, a gate miss, leaving the
safety limits or not taking off ends their race. A world resets once its trained drones are all out.
"""

from __future__ import annotations

import copy
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import io_callback

from lsy_drone_racing.control.ac_mpc import checkpoint
from lsy_drone_racing.control.ac_mpc.model import SO_RPY
from lsy_drone_racing.utils import load_controller

if TYPE_CHECKING:
    from collections.abc import Callable

    from jax import Array
    from ml_collections import ConfigDict
    from numpy.typing import NDArray

    from lsy_drone_racing.control import Controller
    from lsy_drone_racing.control.ac_mpc.networks import Carry

logger = logging.getLogger(__name__)
CONTROL_DIR = Path(__file__).parents[1]


class Opponent(Protocol):
    """Fixed controller of some drones of every world."""

    drones: tuple[int, ...]  # Indices of the drones it flies

    def actions(self, obs: dict[str, Array], new_episode: Array, racing: Array) -> Array:
        """Actions of the opponent's drones in all worlds.

        Args:
            obs: The env observation with leading axes (n_envs, n_drones).
            new_episode: Worlds whose episode starts with this observation with shape (n_envs,).
            racing: Drones still racing with shape (n_envs, n_drones).

        Returns:
            Actions [roll, pitch, yaw, thrust] with shape (n_envs, len(drones), 4).
        """


@dataclass(frozen=True)
class JaxOpponent:
    """Opponent flown by a pure JAX function of the world's observation and the drone's index."""

    drones: tuple[int, ...]
    # (observation of one world with a leading drone axis, drone index) -> action with shape (4,)
    policy: Callable[[dict[str, Array], int], Array]

    def actions(self, obs: dict[str, Array], new_episode: Array, racing: Array) -> Array:
        """Actions of the opponent's drones in all worlds, see `Opponent.actions`."""
        per_drone = [jax.vmap(self.policy, in_axes=(0, None))(obs, rank) for rank in self.drones]
        return jnp.stack(per_drone, axis=1)


@dataclass(frozen=True)
class RecurrentOpponent:
    """Drone 1 flown by a trained recurrent policy, which sees drone 0 through its network."""

    # (own obs, other drone's obs, other drone racing, network state) -> (action (4,), state),
    # see `checkpoint.load_recurrent_policy`
    act: Callable[..., tuple[Array, Carry]]
    start_carry: Carry  # Its opponent network's state at the start of an episode (no world axis)

    def actions(
        self, obs: dict[str, Array], new_episode: Array, racing: Array, carry: Carry
    ) -> tuple[Array, Carry]:
        """Actions of drone 1 in all worlds; the network steps once and restarts with episodes.

        Args:
            obs: The env observation with leading axes (n_envs, 2).
            new_episode: Worlds whose episode starts with this observation with shape (n_envs,).
            racing: Drones still racing with shape (n_envs, 2).
            carry: Network states after the last step, with a leading axis n_envs.

        Returns:
            Actions [roll, pitch, yaw, thrust] with shape (n_envs, 4) and the new network states.
        """
        carry = jax.tree.map(lambda x: jnp.where(new_episode[:, None], 0.0, x), carry)
        own = jax.tree.map(lambda v: v[:, 1], obs)
        other = jax.tree.map(lambda v: v[:, 0], obs)
        return jax.vmap(self.act)(own, other, racing[:, 0], carry)


def recurrent_opponent(directory: Path) -> RecurrentOpponent:
    """Opponent on drone 1 flown by a trained recurrent policy.

    Args:
        directory: Checkpoint directory of the policy.

    Returns:
        The opponent.
    """
    act, carry, _ = checkpoint.load_recurrent_policy(directory)
    return RecurrentOpponent(act, carry)


def policy_opponent(directory: Path, drones: tuple[int, ...]) -> JaxOpponent:
    """Opponent flown by a trained AC-MPC or AC-MLP policy, which sees only its own drone.

    Args:
        directory: Checkpoint directory of the policy.
        drones: Indices of the drones it flies.

    Returns:
        The opponent.

    Raises:
        ValueError: If the policy's MPC is not so_rpy: the opponent keeps no thrust estimate.
    """
    act, meta = checkpoint.load_policy(directory)
    if checkpoint.dynamics(meta) != SO_RPY:
        raise ValueError(f"Opponent policies with {checkpoint.dynamics(meta)} MPCs not supported")

    def policy(world_obs: dict[str, Array], rank: int) -> Array:
        return act(jax.tree.map(lambda v: v[rank], world_obs))

    return JaxOpponent(tuple(drones), policy)


class ControllerOpponent:
    """Opponent flown by a controller file for multi-drone races, run in Python.

    As in `scripts/multi_sim.py`, every drone gets its own instance with `info["rank"]`, built
    fresh at the start of each episode, and the instances see the observation of all drones. An
    instance that raises an error gives zero thrust for the rest of its episode.
    """

    def __init__(self, controller: str, drones: tuple[int, ...], config: ConfigDict, n_envs: int):
        """Load the controller class.

        Args:
            controller: Controller file name in `lsy_drone_racing/control/`.
            drones: Indices of the drones it flies.
            config: The race config of the training env; `env.freq` is set to the env frequency.
            n_envs: Number of worlds of the training env.
        """
        from lsy_drone_racing.control.ac_mpc.env import race_settings  # Avoids an import cycle

        self.drones = tuple(drones)
        self._cls = load_controller(CONTROL_DIR / controller)
        self._config = copy.deepcopy(config)
        self._config.env.freq = np.int64(race_settings(config)[0])
        self._n_envs = n_envs
        self._instances: list[dict[int, Controller | None]] = [{} for _ in range(n_envs)]
        self._last_actions = np.zeros((n_envs, len(self.drones), 4), dtype=np.float32)

    def actions(self, obs: dict[str, Array], new_episode: Array, racing: Array) -> Array:
        """Actions of the opponent's drones in all worlds, see `Opponent.actions`."""
        shape = jax.ShapeDtypeStruct((self._n_envs, len(self.drones), 4), jnp.float32)
        return io_callback(self._host_actions, shape, obs, new_episode, racing, ordered=True)

    def _host_actions(
        self, obs: dict[str, NDArray], new_episode: NDArray, racing: NDArray
    ) -> NDArray[np.float32]:
        """Actions of all instances, building new ones for new episodes; zero for ended drones."""
        obs = {k: np.asarray(v) for k, v in obs.items()}
        actions = np.zeros_like(self._last_actions)
        for world in range(self._n_envs):
            world_obs = {k: v[world] for k, v in obs.items()}
            for index, rank in enumerate(self.drones):
                if new_episode[world] or racing[world, rank]:
                    actions[world, index] = self._drone_action(
                        world, index, rank, world_obs, bool(new_episode[world])
                    )
        self._last_actions = actions
        return actions

    def _drone_action(
        self, world: int, index: int, rank: int, world_obs: dict[str, NDArray], new_episode: bool
    ) -> NDArray[np.float32]:
        """One drone's action; zero thrust once its instance failed in this episode."""
        info = {"rank": rank}
        instances = self._instances[world]
        try:
            if new_episode:
                instances[rank] = self._cls(world_obs, info, self._config)
            elif instances[rank] is None:
                return np.zeros(4, dtype=np.float32)
            else:
                last = self._last_actions[world, index]
                instances[rank].step_callback(last, world_obs, 0.0, False, False, info)
            return instances[rank].compute_control(world_obs, info)
        except Exception:
            logger.exception("Opponent drone %d in world %d failed: zero thrust", rank, world)
            instances[rank] = None
            return np.zeros(4, dtype=np.float32)
