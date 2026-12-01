"""Gate progress controller with the linear shape and small lag and contour weights.

See `gate_progress/controller.py`.
"""

from __future__ import annotations

from lsy_drone_racing.control.gate_progress.controller import GateProgressController
from lsy_drone_racing.control.gate_progress.objective import BARE_TRACKING_SCALE

# Tuned with `scripts/tune_mpcc.py --controller gp_linear` on `config/real_track.toml`, at full
# precision: the closed loop amplifies even rounding-level changes into different flights. The
# progress speed weights correspond to a preferred speed of 12.1 m/s, and 8.0 m/s near unrevealed
# gates. The lag and contour weights are the MPCC++ ones scaled by tracking_scale.
TUNED_OVERRIDES = {
    "q_rates_rp": 0.0039355588078232515,
    "w_obs": 14.212931579185211,
    "w_crash": 13639.858302541521,
    "a_lat": 22.503223499440164,
    "a_brake": 10.75122800989352,
    "horizon": 37,
    "sigma_roll_pitch": 0.5801175170785448,
    "sigma_thrust": 0.165134449993253,
    "sigma_dv_theta": 3.6828226264595156,
    "target_ess": 0.03331562495930123,
    "r_du": [4.013434882984398] * 4,
    "mu": 12.267848921485868,
    "r_v_theta": 0.5051188078892521,
    "r_v_theta_unrevealed": 0.2651338905920355,
    "w_gate_progress": 54.754399751363984,
    "tracking_scale": 0.15046127974872484,
}


class AttitudeGPLinear(GateProgressController):
    """MPPI mainly on the gate progress with the linear shape, within the MPCC++ tunnel."""

    SHAPE = "linear"
    TRACKING_SCALE = BARE_TRACKING_SCALE
    TUNED_OVERRIDES = TUNED_OVERRIDES
