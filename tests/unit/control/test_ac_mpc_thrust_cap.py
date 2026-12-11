"""Tests of AC-MPC drones with less maximal thrust (`thrust_cap`): env and saved policies."""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from lsy_drone_racing.control.ac_mpc import checkpoint
from lsy_drone_racing.control.ac_mpc.env import TrainEnv
from lsy_drone_racing.control.ac_mpc.model import load_model_params
from lsy_drone_racing.control.ac_mpc.ppo import RunningStats
from lsy_drone_racing.envs.race_core import obs
from lsy_drone_racing.utils import load_config

REPO = Path(__file__).parents[3]
CONFIG = REPO / "config/real_track.toml"
POLICY_DIR = REPO / "lsy_drone_racing/control/assets/ac_mpc"
N_ENVS = 2
CAP = 0.6


def climb_speed(thrust_cap: float | None, thrust: float, steps: int = 10) -> np.ndarray:
    """Vertical speed of every world after holding a level attitude at a thrust command."""
    env = TrainEnv(
        load_config(CONFIG), N_ENVS, 0, "cpu", track_start_prob=1.0, thrust_cap=thrust_cap
    )
    state = env.reset()
    action = jnp.tile(jnp.array([0.0, 0.0, 0.0, thrust]), (env.n_agents, 1))
    step = jax.jit(env.step)
    for _ in range(steps):
        state, _, _ = step(state, action)
    return np.asarray(state.data.sim_data.states.vel[:, 0, 2])


@pytest.mark.integration
def test_env_clips_only_thrust_above_the_cap() -> None:
    limit = float(load_model_params("cf21B_500").action_high[3])
    full = climb_speed(None, limit)
    capped = climb_speed(CAP, limit)
    at_cap = climb_speed(None, CAP * limit)
    np.testing.assert_allclose(capped, at_cap, rtol=1e-5)
    assert np.all(capped < full)
    below = 0.9 * CAP * limit
    np.testing.assert_allclose(climb_speed(CAP, below), climb_speed(None, below), rtol=1e-5)


@pytest.mark.integration
def test_load_policy_keeps_the_trained_thrust_cap(tmp_path: Path) -> None:
    tree, meta = checkpoint.load(POLICY_DIR)
    limit = float(load_model_params(meta["drone"]).action_high[3])
    stats = RunningStats(jnp.asarray(tree["obs_mean"]), jnp.asarray(tree["obs_var"]), 1.0)
    world = TrainEnv(load_config(CONFIG), 1, 0, "cpu").reset()
    drone_obs = jax.tree.map(lambda v: v[0, 0], obs(world.data))  # On the start pad: takeoff
    free, _ = checkpoint.load_policy(POLICY_DIR)
    takeoff_thrust = float(free(drone_obs)[3])
    cap = 0.9 * takeoff_thrust / limit
    checkpoint.save(tmp_path, tree["params"], stats, meta | {"thrust_cap": cap})
    capped, capped_meta = checkpoint.load_policy(tmp_path)
    assert capped_meta["thrust_cap"] == cap
    np.testing.assert_allclose(capped(drone_obs)[3], cap * limit, rtol=1e-5)
