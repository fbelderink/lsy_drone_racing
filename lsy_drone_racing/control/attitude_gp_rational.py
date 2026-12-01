"""Gate progress controller with the rational shape and small lag and contour weights.

See `gate_progress/controller.py` and `gate_progress/shape.py`.
"""

from __future__ import annotations

from lsy_drone_racing.control.gate_progress.controller import GateProgressController
from lsy_drone_racing.control.gate_progress.objective import BARE_TRACKING_SCALE

# Tuned with `scripts/tune_mpcc.py --controller gp_rational` on `config/real_track.toml`, at full
# precision: the closed loop amplifies even rounding-level changes into different flights. The
# progress speed weights correspond to a preferred speed of 14.7 m/s, and 6.3 m/s near unrevealed
# gates. The lag and contour weights are the MPCC++ ones scaled by tracking_scale.
TUNED_OVERRIDES = {
    "q_rates_rp": 0.22507865980127073,
    "w_obs": 12.897095357664043,
    "w_crash": 4676.839084741754,
    "a_lat": 22.31912124156952,
    "a_brake": 11.494449447908968,
    "horizon": 40,
    "sigma_roll_pitch": 0.714964156936868,
    "sigma_thrust": 0.1682143803197548,
    "sigma_dv_theta": 4.7741488218307495,
    "target_ess": 0.025696370430580453,
    "r_du": [0.2720845344166355] * 4,
    "mu": 11.983901102397388,
    "r_v_theta": 0.4082203648172154,
    "r_v_theta_unrevealed": 0.5382607965209922,
    "w_gate_progress": 395.2540097189566,
    "tracking_scale": 0.24825174010381656,
}


class AttitudeGPRational(GateProgressController):
    """MPPI mainly on the gate progress with h = (1 - r^2) / (1 + r^2), in the MPCC++ tunnel."""

    SHAPE = "rational"
    TRACKING_SCALE = BARE_TRACKING_SCALE
    TUNED_OVERRIDES = TUNED_OVERRIDES
