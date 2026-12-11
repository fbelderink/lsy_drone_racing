"""What the policy sees of the other drone, and when that drone counts as out of the race.

The opponent network (`networks.OpponentNet`) reads one vector per step: the other drone's position
relative to the own drone, its velocity, its rotation matrix and its body angular velocity. Once the
other drone has crashed or finished, the network's output is masked to zero for the rest of the
episode, and the policy races as if it were alone.
"""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array

from lsy_drone_racing.control.ac_mpc.observation import quat_to_matrix

N_OPP_OBS = 3 + 3 + 9 + 3
# A drone that has been above this height (m) and is below it again has crashed onto the floor
OUT_HEIGHT = 0.05
# The simulator moves disabled drones to [-1, -1, -1]; real drones are never below this height (m)
WARPED_HEIGHT = -0.5


def opponent_input(own_obs: dict[str, Array], opp_obs: dict[str, Array]) -> Array:
    """The opponent network's input vector of one step (not normalized).

    Args:
        own_obs: The own drone's env observation (no drone axis).
        opp_obs: The other drone's env observation (no drone axis).

    Returns:
        [opponent pos - own pos (3), opponent velocity in the world frame (3), opponent rotation
        matrix (9), opponent angular velocity in its body frame (3)] with shape (N_OPP_OBS,).
    """
    return jnp.concatenate(
        (
            opp_obs["pos"] - own_obs["pos"],
            opp_obs["vel"],
            quat_to_matrix(opp_obs["quat"]).reshape(-1),
            opp_obs["ang_vel"],
        )
    )


def opponent_out(airborne: Array, height: Array, gates_passed: Array, n_gates: int) -> Array:
    """Whether the other drone is out of the race, from what a controller observes of it.

    In the simulator a disabled drone is moved below the floor; on the real track a crashed drone
    lies on the floor. A drone still on its start pad has not taken off yet and is not out.

    Args:
        airborne: Whether the other drone has been above `OUT_HEIGHT` in this episode.
        height: The other drone's current height (m).
        gates_passed: The other drone's number of passed gates.
        n_gates: Number of gates of the race.

    Returns:
        True if the other drone crashed or finished.
    """
    crashed = (airborne & (height < OUT_HEIGHT)) | (height < WARPED_HEIGHT)
    return crashed | (gates_passed >= n_gates)
