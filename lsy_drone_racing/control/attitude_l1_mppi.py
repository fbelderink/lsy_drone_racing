"""MPPI with L1 adaptive augmentation, after Kotek et al., "L1-MPPI" (2026).

`AttitudeMPPI` plans with the nominal model as before. An L1 adaptive controller (`mppi/l1.py`)
estimates what that model misses and adds a filtered compensation to MPPI's first command. The
two stay separate (Sec. III-G of the paper): MPPI's thrust estimate, its warm start and its
smoothness cost only see MPPI's own commands, so MPPI does not plan with the compensation and the
two do not counteract each other. MPPI's own disturbance estimate is switched off, since the L1
controller corrects the same errors.

Optionally the planning state is propagated over the command latency with the last MPPI command
(Sec. III-F), see `L1Config.delay_s`. The L1 parameters are loaded from
`config/controllers/attitude_l1_mppi.toml` and can be overridden in a race config's
`[controller.l1]` section; the MPPI parameters as in `AttitudeMPPI`.
"""

from __future__ import annotations

from dataclasses import fields
from typing import TYPE_CHECKING

import jax
import numpy as np
from crazyflow.dynamics import Dynamics, load_params

from lsy_drone_racing.control.attitude_mppi import AttitudeMPPI
from lsy_drone_racing.control.mppi.dynamics import action_limits, discretize, dynamics_step
from lsy_drone_racing.control.mppi.l1 import (
    DEFAULT_L1_CONFIG_FILE,
    MAX_POLE_STEP,
    L1State,
    l1_step,
    load_l1_config,
    reset_state,
)
from lsy_drone_racing.utils.flight_log import L1MPPIStepRecord

if TYPE_CHECKING:
    from jax import Array
    from numpy.typing import NDArray

    from lsy_drone_racing.control.utils.types import ObservationDict


class AttitudeL1MPPI(AttitudeMPPI):
    """Sampling-based MPC with L1 adaptive augmentation, using the attitude interface."""

    # Low-pass filter the compensation before the limits instead of the applied one, see `l1_step`
    _filter_desired = False
    # Parameter file of the L1 controller; subclasses tuned on their own have their own file
    _l1_config_file = DEFAULT_L1_CONFIG_FILE

    def __init__(self, obs: dict[str, NDArray[np.floating]], info: dict, config: dict):
        """Initialize the controller.

        Args:
            obs: The initial observation of the environment's state.
            info: Additional environment information from the reset.
            config: The race configuration.

        Raises:
            ValueError: If an observer pole is not positive or too fast for the control step.
        """
        l1_cfg = self._l1_cfg = load_l1_config(
            self._l1_config_file, overrides=config.controller.get("l1", {})
        )
        dt = 1.0 / config.env.freq
        poles = (l1_cfg.a_v, l1_cfg.a_w)
        if not (min(poles) > 0 and max(poles) * dt <= MAX_POLE_STEP):
            raise ValueError(
                f"Observer poles must lie in (0, {MAX_POLE_STEP / dt:.0f}] 1/s at {1 / dt:.0f} Hz"
            )
        # Needed by `_state`, which the warm-up call in `AttitudeMPPI.__init__` already uses
        self._delay_step = None
        if l1_cfg.delay_s > 0:
            params = load_params(Dynamics.so_rpy_rotor_drag, config.sim.drone)
            disc = jax.tree.map(lambda a: a[0], discretize(params, np.array([l1_cfg.delay_s])))
            self._delay_step = jax.jit(
                lambda x, u: dynamics_step(x, u, params, l1_cfg.delay_s, disc)
            )

        super().__init__(obs, info, config)

        # The L1 controller corrects the errors MPPI's disturbance estimate would correct
        self._cfg.disturbance.alpha = 0.0
        self._lo, self._hi = (np.asarray(a, dtype=np.float64) for a in action_limits(self._params))
        self._l1: L1State | None = None  # None until the drone is airborne
        self._u_mppi = np.asarray(self._u_prev, dtype=np.float32)

    def compute_control(
        self, obs: ObservationDict, info: dict | None = None
    ) -> NDArray[np.floating]:
        """Compute MPPI's command and add the L1 compensation.

        Args:
            obs: The current observation of the environment.
            info: Optional additional information as a dictionary.

        Returns:
            The command [roll, pitch, yaw, thrust] as a numpy array.
        """
        self._u_mppi = super().compute_control(obs, info)
        # The measured state with the thrust MPPI planned with, lagged from MPPI's commands only
        x = np.array(super()._state(obs), dtype=np.float64)
        x[12] = self._plan_thrust

        # The ground holds the drone before takeoff, which the model does not know about
        if obs["pos"][2] < self._z_takeoff:
            self._l1 = None
            return self._u_mppi
        if self._l1 is None:
            self._l1 = reset_state(x[6:12])
        self._l1, action = l1_step(
            self._l1,
            z=x[6:12],
            x=x,
            u_mppi=self._u_mppi,
            params=self._params,
            cfg=self._l1_cfg,
            ts=self._dt,
            lo=self._lo,
            hi=self._hi,
            filter_desired=self._filter_desired,
        )
        return action.astype(np.float32)

    def _state(self, obs: ObservationDict) -> Array:
        """Planning state: the measured state, propagated over the command latency if set."""
        x = super()._state(obs)
        if self._delay_step is None:
            return x
        return self._delay_step(x, self._u_prev)

    def episode_callback(self):
        """Reset the internal state."""
        super().episode_callback()
        self._l1 = None

    def log_step(
        self, t: float, obs: ObservationDict, action: NDArray, compute_ms: float
    ) -> L1MPPIStepRecord:
        """The record of the last control step, with the MPPI and the L1 internals."""
        base = super().log_step(t, obs, action, compute_ms)
        l1 = self._l1 if self._l1 is not None else reset_state(np.zeros(6))
        return L1MPPIStepRecord(
            **{f.name: getattr(base, f.name) for f in fields(base)},
            u_mppi=np.array(self._u_mppi, dtype=np.float32),
            u_l1=np.array(l1.u_l1, dtype=np.float32),
            u_l1_desired=np.array(l1.u_desired, dtype=np.float32),
            sigma_m=np.array(l1.sigma_m, dtype=np.float32),
            sigma_um=np.array(l1.sigma_um, dtype=np.float32),
            z_hat=np.array(l1.z_hat, dtype=np.float32),
        )

    def log_config(self) -> dict:
        """The resolved MPPI and L1 parameters."""
        return {"mppi": self._cfg, "l1": self._l1_cfg}
