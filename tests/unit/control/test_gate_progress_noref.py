from dataclasses import asdict, replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from crazyflow.dynamics import Dynamics, load_params

from lsy_drone_racing.control.gate_progress.noref import (
    NoRefMPPI,
    Scene,
    noref_update,
    rollout_cost,
)
from lsy_drone_racing.control.gate_progress.noref_controller import load_noref_params
from lsy_drone_racing.control.gate_progress.shape import SHAPES
from lsy_drone_racing.control.mpcc.config import CONFIG_DIR, weights_dict
from lsy_drone_racing.control.mppi.dynamics import action_limits, discretize, hover_thrust

NOREF_FILES = sorted(CONFIG_DIR.glob("attitude_gp_noref_*.toml"))
# Two gates facing +x: the next one at x = 0, the one after it at x = 2. The drone started at x = -2
SCENE = Scene(
    gates=jnp.array([[0.0, 0.0, 1.0, 1.0, 0.0, 0.0], [2.0, 0.0, 1.0, 1.0, 0.0, 0.0]]),
    obstacles_pos=jnp.array([[0.0, 2.5, 1.5]]),
    obstacles_inflation=jnp.zeros(1),
    pos_limits=jnp.array([[-3.0, -3.0, -1e-3], [3.0, 3.0, 2.0]]),
    next_gates=jnp.array([[0.0, 0.0, 1.0, 1.0, 0.0, 0.0], [2.0, 0.0, 1.0, 1.0, 0.0, 0.0]]),
    next_gates_active=jnp.array([True, True]),
    starts=jnp.array([[-2.0, 0.0, 1.0], [0.0, 0.0, 1.0]]),
)
RADII = (0.086, 0.02, 0.015)
NO_SMOOTHNESS = {"q_rates_rp": 0.0, "q_rates_yaw": 0.0, "r_du": jnp.zeros(4)}


def states(start: list[float], end: list[float], n: int) -> jnp.ndarray:
    """States at rest at positions evenly spaced from start to end with shape (n, 13)."""
    return jnp.zeros((n, 13)).at[:, :3].set(jnp.linspace(jnp.array(start), jnp.array(end), n))


def cost(X: jnp.ndarray, w_crash: float = 0.0, w_gate_progress: float = 0.0) -> float:
    """rollout_cost of a trajectory with only the crash cost and the gate progress reward."""
    collision = {"w_obs": 0.0, "obstacle_sigma": 0.1, "w_crash": w_crash}
    U = jnp.zeros((len(X) - 1, 4))
    return float(
        rollout_cost(
            X, U, U[0], SCENE, RADII, NO_SMOOTHNESS, collision, w_gate_progress, SHAPES["linear"]
        )
    )


@pytest.mark.unit
def test_passed_gate_earns_the_full_reward_at_every_later_state():
    # Through the first gate in steps of 0.1 m to x = 0.1, then hovering there for 10 more steps
    X = states([-1.0, 0.0, 1.0], [0.1, 0.0, 1.0], 12)
    X = jnp.concatenate((X, jnp.tile(X[-1], (10, 1))))
    # Linear shape: G = 1 - |x| / 2 before the gate, 1 + (1 - 1.9 / 2) = 1.05 behind it
    before_pass = sum(1.0 - 0.1 * i / 2 for i in range(11))
    assert -cost(X, w_gate_progress=1.0) == pytest.approx(before_pass + 11 * 1.05, abs=1e-4)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("start", "end", "crashed"),
    [
        ([-1.0, 0.0, 1.0], [1.0, 0.0, 1.0], False),  # Through the opening
        ([-1.0, 0.5, 1.0], [1.0, 0.5, 1.0], True),  # Beside the frame, missing the gate
        ([-1.0, 0.0, 1.6], [1.0, 0.0, 1.6], True),  # Above the frame, missing the gate
    ],
)
def test_missing_a_gate_counts_as_a_crash(start: list[float], end: list[float], crashed: bool):
    X = states(start, end, 11)
    crash_cost = cost(X, w_crash=1.0)
    if crashed:
        # The plane is crossed between steps 4 and 5, and steps 5 to 10 count as crashed
        assert crash_cost == pytest.approx(6.0)
    else:
        assert crash_cost == 0.0


@pytest.mark.unit
def test_missed_gate_earns_no_progress_after_the_crash():
    # Crossing beside the first gate's frame at step 10, then flying on to the second gate
    X = states([-1.0, 0.8, 1.0], [2.0, 0.0, 1.0], 31)
    held = jnp.concatenate((X[:11], jnp.tile(X[10], (20, 1))))
    assert cost(X, w_gate_progress=1.0) == pytest.approx(cost(held, w_gate_progress=1.0))


@pytest.mark.unit
@pytest.mark.parametrize("path", NOREF_FILES, ids=[path.stem for path in NOREF_FILES])
def test_parameter_files_load(path: Path):
    params = load_noref_params(path)
    assert path.stem.endswith(params.shape)
    assert len(params.weights.r_du) == 4


@pytest.mark.unit
def test_params_reject_unknown_names_and_shapes():
    with pytest.raises(KeyError, match="w_gate_pass"):
        load_noref_params(NOREF_FILES[0], {"w_gate_pass": 1.0})
    params = replace(load_noref_params(NOREF_FILES[0]), shape="square")
    with pytest.raises(KeyError, match="square"):
        NoRefMPPI({}, None, params)


@pytest.mark.unit
def test_noref_update_returns_commands_within_the_limits():
    horizon, n_samples, dt = 5, 32, 0.02
    params = load_params(Dynamics.so_rpy_rotor_drag, "cf21B_500")
    thrust = hover_thrust(params)
    # Hovering 1 m before the first gate, with the thrust state at hover thrust
    x0 = jnp.zeros(13).at[:3].set(jnp.array([-1.0, 0.0, 1.0])).at[12].set(thrust)
    U_nom = jnp.tile(jnp.array([0.0, 0.0, 0.0, thrust]), (horizon, 1))
    noref = load_noref_params(NOREF_FILES[0])

    U_new, _, _, vis_pos, _, mean_path = noref_update(
        key=jax.random.key(0),
        x0=x0,
        U_nom=U_nom,
        u_prev=U_nom[0],
        scene=SCENE,
        radii=RADII,
        params=params,
        dt=dt,
        disc=discretize(params, np.full(horizon, dt)),
        n_samples=n_samples,
        sigma=jnp.array([0.3, 0.3, 0.0, 0.1]),
        target_ess=0.05,
        weights=weights_dict(noref.weights),
        collision_weights=asdict(noref.collision),
        w_gate_progress=noref.w_gate_progress,
        shape_fn=SHAPES[noref.shape],
    )

    low, high = action_limits(params)
    assert U_new.shape == (horizon, 4)
    assert vis_pos.shape[1:] == (horizon + 1, 3)
    assert mean_path.shape == (horizon + 1, 3)
    assert np.all(np.isfinite(U_new)) and np.all(np.isfinite(mean_path))
    assert np.all(U_new >= low - 1e-6) and np.all(U_new <= high + 1e-6)
