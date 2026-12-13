"""Search spaces of the MPCC tunings: the unit cube mapped to controller parameters.

TuRBO works on the unit cube [0, 1]^d. Every dimension maps to one search variable, on a log scale
for weights. A `SearchSpace` holds the variables of one controller, how they become the controller's
parameter overrides (`config.controller.params`), and the controller's current values of them.

For MPCC++, two search variables are speeds instead of weights: the preferred progress speed
mu / (2 r_v_theta) and the preferred progress speed near an unrevealed gate, since the weights
themselves are tightly coupled to mu. Its variables form a cost and a sampling block, which
`scripts/tune_mpcc.py tune-alternating` tunes in turns.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from lsy_drone_racing.control.attitude_mppi_mpcc_pmm import default_params as pmm_default_params
from lsy_drone_racing.control.attitude_mppi_mpcc_pp import default_params as pp_default_params

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from numpy.typing import NDArray

    from lsy_drone_racing.control.mpcc.config import MPCCPPParams


@dataclass(frozen=True)
class Bound:
    """Range of one search variable.

    Attributes:
        name: Name of the search variable.
        low: Lower end of the range.
        high: Upper end of the range.
        log: Whether the unit interval maps to the range on a log scale.
    """

    name: str
    low: float
    high: float
    log: bool


@dataclass(frozen=True)
class SearchSpace:
    """The tuned variables of one controller.

    Attributes:
        controller: Controller file name in `lsy_drone_racing/control/`.
        bounds: Range of every search variable, in the order of the unit cube's dimensions.
        to_overrides: Converts the search variables to the controller's parameter overrides,
            which must be JSON-serializable.
        default_values: Returns the search variables of the controller's current defaults.
        blocks: Names of the search variables of each block, for a search that tunes one block at
            a time (`scripts/tune_mpcc.py tune-alternating`); None if the space has no blocks.
    """

    controller: str
    bounds: tuple[Bound, ...]
    to_overrides: Callable[[dict[str, float]], dict]
    default_values: Callable[[], dict[str, float]]
    blocks: dict[str, tuple[str, ...]] | None = None

    @property
    def dim(self) -> int:
        """Number of search variables."""
        return len(self.bounds)

    def block_indices(self, block: str) -> tuple[int, ...]:
        """Unit cube dimensions of the variables of one block.

        Args:
            block: Name of the block, a key of `blocks`.

        Returns:
            The dimensions in increasing order.

        Raises:
            ValueError: If the space has no block of this name.
        """
        if self.blocks is None or block not in self.blocks:
            raise ValueError(f"The search space has no block {block!r}")
        names = self.blocks[block]
        return tuple(i for i, bound in enumerate(self.bounds) if bound.name in names)

    def unit_to_values(self, x: NDArray[np.floating]) -> dict[str, float]:
        """Map a point of the unit cube to the search variables.

        Args:
            x: Point in [0, 1]^d with shape (d,), ordered as `bounds`.

        Returns:
            The search variables by name.
        """
        values = {}
        for bound, u in zip(self.bounds, np.asarray(x, dtype=float), strict=True):
            if bound.log:
                values[bound.name] = float(bound.low * (bound.high / bound.low) ** u)
            else:
                values[bound.name] = float(bound.low + (bound.high - bound.low) * u)
        return values

    def values_to_unit(self, values: dict[str, float]) -> NDArray[np.floating]:
        """Map the search variables to a point of the unit cube, the inverse of `unit_to_values`.

        Args:
            values: The search variables by name.

        Returns:
            The point with shape (d,), outside [0, 1] for values outside the ranges.
        """
        x = []
        for bound in self.bounds:
            value = values[bound.name]
            if bound.log:
                x.append(np.log(value / bound.low) / np.log(bound.high / bound.low))
            else:
                x.append((value - bound.low) / (bound.high - bound.low))
        return np.array(x)


# MPCC++ with fixed tunnel, obstacle, crash and gate weights: its cost parameters and its sampling
# parameters, tuned one block at a time
MPCC_PP_BLOCKS = {
    "cost": (
        "q_lag",
        "q_contour_h",
        "q_contour_v",
        "r_du_scale",
        "mu",
        "v_pref",
        "v_slow",
        "a_lat",
        "a_brake",
    ),
    "sampling": ("sigma_roll_pitch", "sigma_thrust", "sigma_dv_theta", "target_ess"),
}
MPCC_PP_BOUNDS = (
    Bound("q_lag", 30.0, 10_000.0, log=True),
    Bound("q_contour_h", 5.0, 500.0, log=True),
    Bound("q_contour_v", 1.0, 1000.0, log=True),
    Bound("r_du_scale", 0.1, 10.0, log=True),  # Factor on the file's command change weights
    Bound("mu", 10.0, 400.0, log=True),
    Bound("v_pref", 3.0, 30.0, log=False),  # Preferred progress speed in m/s
    Bound("v_slow", 1.0, 8.0, log=False),  # Preferred progress speed near unrevealed gates in m/s
    Bound("a_lat", 8.0, 25.0, log=False),  # Sideways acceleration of the speed profile in m/s^2
    Bound("a_brake", 4.0, 16.0, log=False),  # Deceleration of the speed profile in m/s^2
    # Roll and pitch command noise in rad; the commands are limited to +-1 rad
    Bound("sigma_roll_pitch", 0.15, 1.0, log=False),
    Bound("sigma_thrust", 0.05, 0.4, log=False),  # Thrust command noise in N
    Bound("sigma_dv_theta", 1.0, 10.0, log=False),  # Progress acceleration noise in m/s^2
    Bound("target_ess", 0.01, 0.15, log=True),  # Fraction of samples that effectively count
)
# Search variables that are passed on as overrides unchanged
MPCC_PP_DIRECT = (
    "q_lag",
    "q_contour_h",
    "q_contour_v",
    "a_lat",
    "a_brake",
    "sigma_roll_pitch",
    "sigma_thrust",
    "sigma_dv_theta",
    "target_ess",
)


def mpcc_pp_overrides(
    values: dict[str, float], start: MPCCPPParams, direct: Sequence[str] = MPCC_PP_DIRECT
) -> dict:
    """Convert the MPCC++ search variables to overrides, see `mpcc/config.load_params`.

    The progress speed weights follow from the preferred speeds, which are where the progress
    reward mu * v balances the cost r * v^2: v = mu / (2 r).

    The penalties on what the sampling noise causes follow the noise, so that a change of the noise
    keeps their balance with the other costs: the roll and pitch command change weights and the
    roll and pitch rate weight scale with (start's sigma_roll_pitch / sigma_roll_pitch)^2, the
    thrust command change weight with the same ratio of sigma_thrust. There is no yaw noise, so the
    yaw weight only follows r_du_scale.

    Args:
        values: The search variables by name.
        start: Parameters that the search starts from, whose command change weights r_du_scale
            multiplies.
        direct: The search variables that are passed on unchanged.

    Returns:
        The overrides by name, JSON-serializable.
    """
    mu = values["mu"]
    r_v_theta = mu / (2 * values["v_pref"])
    # No extra weight if the slow speed is above the preferred speed
    r_v_theta_unrevealed = max(0.0, mu / (2 * values["v_slow"]) - r_v_theta)
    rp_ratio = (start.sampling.sigma_roll_pitch / values["sigma_roll_pitch"]) ** 2
    thrust_ratio = (start.sampling.sigma_thrust / values["sigma_thrust"]) ** 2
    roll, pitch, yaw, thrust = start.weights.r_du
    r_du_base = (roll * rp_ratio, pitch * rp_ratio, yaw, thrust * thrust_ratio)
    overrides = {name: values[name] for name in direct}
    overrides |= {
        "r_du": [values["r_du_scale"] * float(base) for base in r_du_base],
        "q_rates_rp": start.weights.q_rates_rp * rp_ratio,
        "mu": mu,
        "r_v_theta": r_v_theta,
        "r_v_theta_unrevealed": r_v_theta_unrevealed,
    }
    return overrides


def mpcc_pp_default_values(params: MPCCPPParams) -> dict[str, float]:
    """The MPCC++ search variables of the given parameters.

    Args:
        params: Parameters to read the variables from.

    Returns:
        The search variables by name, with r_du_scale = 1.
    """
    weights = params.weights
    mu = weights.mu
    r_v_theta = weights.r_v_theta
    sampling = params.sampling
    return {
        "q_lag": weights.q_lag,
        "q_contour_h": weights.q_contour_h,
        "q_contour_v": weights.q_contour_v,
        "r_du_scale": 1.0,
        "mu": mu,
        "v_pref": mu / (2 * r_v_theta),
        "v_slow": mu / (2 * (r_v_theta + weights.r_v_theta_unrevealed)),
        "a_lat": params.a_lat,
        "a_brake": params.a_brake,
        "sigma_roll_pitch": sampling.sigma_roll_pitch,
        "sigma_thrust": sampling.sigma_thrust,
        "sigma_dv_theta": sampling.sigma_dv_theta,
        "target_ess": sampling.target_ess,
    }


def mpcc_pp_space() -> SearchSpace:
    """Search space of MPCC++, in a cost and a sampling block, starting from the controller's file.

    The tunnel, obstacle, crash and gate weights, the horizon and the number of samples are fixed.

    Returns:
        The search space, whose defaults are the parameters of the controller's file.
    """
    start = pp_default_params()
    return SearchSpace(
        "attitude_mppi_mpcc_pp.py",
        MPCC_PP_BOUNDS,
        lambda values: mpcc_pp_overrides(values, start),
        lambda: mpcc_pp_default_values(start),
        blocks=MPCC_PP_BLOCKS,
    )


MPCC_PMM_BOUNDS = (
    Bound("q_nom", 30.0, 1000.0, log=True),  # Contour weight away from gates
    Bound("q_wp", 30.0, 5000.0, log=True),  # Additional contour weight at gates
    Bound("q_lag", 200.0, 5000.0, log=True),
    Bound("r_du_scale", 0.1, 10.0, log=True),  # Weight of all four command changes
    Bound("mu", 5.0, 200.0, log=True),
    Bound("a_lat", 8.0, 20.0, log=False),  # Sideways acceleration of the speed profile in m/s^2
    Bound("a_brake", 4.0, 16.0, log=False),  # Deceleration of the speed profile in m/s^2
    Bound("v_slow", 1.0, 8.0, log=False),  # Progress speed limit near unrevealed gates in m/s
    Bound("w_obs", 3.0, 300.0, log=True),
    Bound("w_crash", 300.0, 30_000.0, log=True),
    Bound("w_gate_pass", 10.0, 10_000.0, log=True),  # Reward for passing a gate
)

# Search variables that are passed on as overrides unchanged
MPCC_PMM_DIRECT = (
    "q_nom",
    "q_wp",
    "q_lag",
    "mu",
    "a_lat",
    "a_brake",
    "v_slow",
    "w_obs",
    "w_crash",
    "w_gate_pass",
)


def mpcc_pmm_overrides(values: dict[str, float]) -> dict:
    """Convert the PMM MPCC search variables to overrides, see `mpcc/config.load_params`.

    Args:
        values: The search variables by name.

    Returns:
        The overrides by name, JSON-serializable.
    """
    overrides = {name: values[name] for name in MPCC_PMM_DIRECT}
    overrides["r_du"] = [values["r_du_scale"]] * 4
    return overrides


def mpcc_pmm_default_values() -> dict[str, float]:
    """The PMM MPCC search variables of the controller's current defaults.

    Returns:
        The search variables by name.
    """
    params = pmm_default_params()
    weights = params.weights
    return {
        "q_nom": weights.q_nom,
        "q_wp": weights.q_wp,
        "q_lag": weights.q_lag,
        # All four channels have the same weight
        "r_du_scale": float(weights.r_du[0]),
        "mu": weights.mu,
        "a_lat": params.a_lat,
        "a_brake": params.a_brake,
        "v_slow": params.limits.v_slow,
        "w_obs": params.collision.w_obs,
        "w_crash": params.collision.w_crash,
        "w_gate_pass": params.collision.w_gate_pass,
    }


MPCC_PMM_SPACE = SearchSpace(
    "attitude_mppi_mpcc_pmm.py", MPCC_PMM_BOUNDS, mpcc_pmm_overrides, mpcc_pmm_default_values
)

SEARCH_SPACES = {"pp": mpcc_pp_space(), "pmm": MPCC_PMM_SPACE}
