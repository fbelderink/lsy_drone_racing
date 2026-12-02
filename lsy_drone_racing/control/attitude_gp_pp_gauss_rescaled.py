"""Gate progress controller with the rescaled Gaussian shape on the full MPCC++ cost.

See `gate_progress/controller.py` and `gate_progress/shape.py`.
"""

from __future__ import annotations

from lsy_drone_racing.control.gate_progress.controller import GateProgressController

# Tuned with `scripts/tune_mpcc.py --controller gp_pp_gauss_rescaled` on `config/real_track.toml`,
# at full precision: the closed loop amplifies even rounding-level changes into different flights.
# The progress speed weights correspond to a preferred speed of 14.3 m/s, and 2.4 m/s near
# unrevealed gates.
TUNED_OVERRIDES = {
    "q_lag": 1822.7889351685926,
    "q_contour_h": 281.20151256027265,
    "q_contour_v": 1.0338004218588983,
    "q_rates_rp": 0.0175470960543379,
    "w_obs": 14.617050606949707,
    "w_crash": 786.0508194183983,
    "a_lat": 20.824972323372243,
    "a_brake": 8.765844465343825,
    "horizon": 35,
    "sigma_roll_pitch": 0.571065357189882,
    "sigma_thrust": 0.16418151406400905,
    "sigma_dv_theta": 4.74089033661963,
    "target_ess": 0.03933919169061285,
    "r_du": [1.1620331382386926] * 4,
    "mu": 134.14607251253847,
    "r_v_theta": 4.681372818216558,
    "r_v_theta_unrevealed": 22.81459038111144,
    "w_gate_progress": 79.30164476328085,
}


class AttitudeGPPPGaussRescaled(GateProgressController):
    """MPPI on the MPCC++ cost plus the gate progress with the rescaled Gaussian shape."""

    SHAPE = "gauss_rescaled"
    TRACKING_SCALE = 1.0
    TUNED_OVERRIDES = TUNED_OVERRIDES
