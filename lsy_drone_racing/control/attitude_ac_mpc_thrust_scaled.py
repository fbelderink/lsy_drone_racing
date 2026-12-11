"""AC-MPC policy whose collective thrust is scaled down, as on a drone with a drained battery.

A drained battery makes the same motor command produce less thrust. This controller models that by
multiplying the policy's thrust command by `AC_MPC_THRUST_SCALE` (default 1, i.e. unchanged) after
the policy has computed it, so the policy does not know about the loss. Roll, pitch and yaw are
passed on unchanged. The policy checkpoint is chosen as in `attitude_ac_mpc.py`.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

from lsy_drone_racing.control.attitude_ac_mpc import AttitudeACMPC

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

THRUST_INDEX = 3  # Position of the collective thrust in the action [roll, pitch, yaw, thrust]


def thrust_scale() -> float:
    """The thrust scale from `AC_MPC_THRUST_SCALE`, 1 if unset.

    Raises:
        ValueError: If the scale is not positive.
    """
    scale = float(os.environ.get("AC_MPC_THRUST_SCALE", "1"))
    if scale <= 0:
        raise ValueError(f"AC_MPC_THRUST_SCALE must be positive, got {scale}")
    return scale


def scale_thrust(action: NDArray[np.floating], scale: float) -> NDArray[np.floating]:
    """Multiply the collective thrust of an attitude action by `scale`.

    Args:
        action: The action [roll, pitch, yaw, thrust] with shape (4,); thrust in N.
        scale: Factor applied to the thrust.

    Returns:
        A copy of the action with the thrust scaled.
    """
    scaled = action.copy()
    scaled[THRUST_INDEX] *= scale
    return scaled


class AttitudeACMPCThrustScaled(AttitudeACMPC):
    """AC-MPC policy with its thrust command scaled by `AC_MPC_THRUST_SCALE`."""

    def __init__(self, obs: dict[str, NDArray[np.floating]], info: dict, config: dict):
        """Load the policy and read the thrust scale.

        Args:
            obs: The initial observation of the environment's state.
            info: The initial environment information from the reset.
            config: The race configuration.
        """
        super().__init__(obs, info, config)
        self._thrust_scale = thrust_scale()

    def compute_control(
        self, obs: dict[str, NDArray[np.floating]], info: dict | None = None
    ) -> NDArray[np.floating]:
        """Compute the policy's attitude command and scale its thrust.

        Args:
            obs: The current observation of the environment.
            info: Optional additional information.

        Returns:
            The action [roll, pitch, yaw, thrust].
        """
        return scale_thrust(super().compute_control(obs, info), self._thrust_scale)
