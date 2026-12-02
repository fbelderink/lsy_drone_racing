"""Gate progress controller with the linear shape on the full MPCC++ cost.

See `gate_progress/controller.py`.
"""

from __future__ import annotations

from lsy_drone_racing.control.gate_progress.controller import GateProgressController

# Tuned with `scripts/tune_mpcc.py --controller gp_pp_linear` on `config/real_track.toml`, at full
# precision: the closed loop amplifies even rounding-level changes into different flights. The
# progress speed weights correspond to a preferred speed of 8.6 m/s, and 7.4 m/s near
# unrevealed gates.
TUNED_OVERRIDES = {
    "q_lag": 71.60538796790443,
    "q_contour_h": 67.49776480767548,
    "q_contour_v": 241.38476971971986,
    "q_rates_rp": 0.0013534927191510447,
    "w_obs": 10.13369056777414,
    "w_crash": 16722.334135753284,
    "a_lat": 17.268968184099357,
    "a_brake": 7.991394010887172,
    "horizon": 33,
    "sigma_roll_pitch": 0.4594649914938793,
    "sigma_thrust": 0.23115369735969216,
    "sigma_dv_theta": 2.3571629718693465,
    "target_ess": 0.04292292081815368,
    "r_du": [3.8017468553111544] * 4,
    "mu": 24.013585304913548,
    "r_v_theta": 1.3953182953451229,
    "r_v_theta_unrevealed": 0.22295554409249396,
    "w_gate_progress": 161.17770723652248,
}


class AttitudeGPPPLinear(GateProgressController):
    """MPPI on the MPCC++ cost plus the gate progress with the linear shape."""

    SHAPE = "linear"
    TRACKING_SCALE = 1.0
    TUNED_OVERRIDES = TUNED_OVERRIDES
