"""Gate progress controller with the rational shape on the full MPCC++ cost.

See `gate_progress/controller.py` and `gate_progress/shape.py`.
"""

from __future__ import annotations

from lsy_drone_racing.control.gate_progress.controller import GateProgressController

# Tuned with `scripts/tune_mpcc.py --controller gp_pp_rational` on `config/real_track.toml`, at full
# precision: the closed loop amplifies even rounding-level changes into different flights. The
# progress speed weights correspond to a preferred speed of 9.0 m/s, and 1.4 m/s near
# unrevealed gates.
TUNED_OVERRIDES = {
    "q_lag": 62.85144845904317,
    "q_contour_h": 98.65237132764754,
    "q_contour_v": 891.2505708245225,
    "q_rates_rp": 0.02158621708903555,
    "w_obs": 35.91044931342832,
    "w_crash": 2430.4950728911545,
    "a_lat": 11.917490229010582,
    "a_brake": 7.720023989677429,
    "horizon": 35,
    "sigma_roll_pitch": 0.6129190957577618,
    "sigma_thrust": 0.17444798289265706,
    "sigma_dv_theta": 2.3261421024799347,
    "target_ess": 0.03574673398867154,
    "r_du": [0.32757946189513976] * 4,
    "mu": 35.0109630817971,
    "r_v_theta": 1.9412675152718757,
    "r_v_theta_unrevealed": 10.865734129156081,
    "w_gate_progress": 267.57834671648254,
}


class AttitudeGPPPRational(GateProgressController):
    """MPPI on the MPCC++ cost plus the gate progress with h = (1 - r^2) / (1 + r^2)."""

    SHAPE = "rational"
    TRACKING_SCALE = 1.0
    TUNED_OVERRIDES = TUNED_OVERRIDES
