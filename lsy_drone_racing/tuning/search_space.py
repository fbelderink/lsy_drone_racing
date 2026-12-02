"""Search spaces of the MPCC tunings: the unit cube mapped to controller parameters.

TuRBO works on the unit cube [0, 1]^d. Every dimension maps to one search variable, on a log scale
for weights. A `SearchSpace` holds the variables of one controller, how they become the controller's
parameter overrides (`config.controller.params`), and the controller's current values of them.

For MPCC++, two search variables are speeds instead of weights: the preferred progress speed
mu / (2 r_v_theta) and the preferred progress speed near an unrevealed gate, since the weights
themselves are tightly coupled to mu.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING

import numpy as np

from lsy_drone_racing.control.attitude_gp_linear import TUNED_OVERRIDES as GP_LINEAR_OVERRIDES
from lsy_drone_racing.control.attitude_gp_pp_gauss_rescaled import (
    TUNED_OVERRIDES as GP_PP_GAUSS_RESCALED_OVERRIDES,
)
from lsy_drone_racing.control.attitude_gp_pp_linear import TUNED_OVERRIDES as GP_PP_LINEAR_OVERRIDES
from lsy_drone_racing.control.attitude_gp_pp_rational import (
    TUNED_OVERRIDES as GP_PP_RATIONAL_OVERRIDES,
)
from lsy_drone_racing.control.attitude_gp_rational import TUNED_OVERRIDES as GP_RATIONAL_OVERRIDES
from lsy_drone_racing.control.attitude_mppi_mpcc_pmm import default_params as pmm_default_params
from lsy_drone_racing.control.gate_progress.objective import (
    BARE_TRACKING_SCALE,
    TRACKING_WEIGHTS,
    GateProgressParams,
)
from lsy_drone_racing.control.mpcc.cost_pp import MPCCPPParams

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray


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
    """

    controller: str
    bounds: tuple[Bound, ...]
    to_overrides: Callable[[dict[str, float]], dict]
    default_values: Callable[[], dict[str, float]]

    @property
    def dim(self) -> int:
        """Number of search variables."""
        return len(self.bounds)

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


MPCC_PP_BOUNDS = (
    Bound("q_lag", 30.0, 10_000.0, log=True),
    Bound("q_contour_h", 5.0, 500.0, log=True),
    Bound("q_contour_v", 1.0, 1000.0, log=True),
    Bound("q_rates_rp", 1e-3, 1.0, log=True),
    Bound("r_du_scale", 0.1, 10.0, log=True),  # Weight of all four command changes
    Bound("mu", 10.0, 400.0, log=True),
    Bound("v_pref", 3.0, 20.0, log=False),  # Preferred progress speed in m/s
    Bound("v_slow", 1.0, 8.0, log=False),  # Preferred progress speed near unrevealed gates in m/s
    Bound("w_obs", 10.0, 3000.0, log=True),
    Bound("w_crash", 100.0, 30_000.0, log=True),
    Bound("a_lat", 8.0, 25.0, log=False),  # Sideways acceleration of the speed profile in m/s^2
    Bound("a_brake", 4.0, 16.0, log=False),  # Deceleration of the speed profile in m/s^2
    Bound("w_gate_pass", 10.0, 10_000.0, log=True),  # Reward for passing a gate
    Bound("horizon", 30.0, 45.0, log=False),  # Planning steps, rounded
    Bound("sigma_roll_pitch", 0.15, 0.75, log=False),  # Roll and pitch command noise in rad
    Bound("sigma_thrust", 0.05, 0.25, log=False),  # Thrust command noise in N
    Bound("sigma_dv_theta", 1.0, 6.0, log=False),  # Progress acceleration noise in m/s^2
    Bound("target_ess", 0.01, 0.2, log=True),  # Fraction of samples that effectively count
)

# MPCC++ search variables that are passed on to `MPCCPPParams.from_overrides` unchanged
MPCC_PP_DIRECT = (
    "q_lag",
    "q_contour_h",
    "q_contour_v",
    "q_rates_rp",
    "w_obs",
    "w_crash",
    "a_lat",
    "a_brake",
    "w_gate_pass",
    "horizon",
    "sigma_roll_pitch",
    "sigma_thrust",
    "sigma_dv_theta",
    "target_ess",
)


def mpcc_pp_overrides(values: dict[str, float]) -> dict:
    """Convert the MPCC++ search variables to overrides, see `MPCCPPParams.from_overrides`.

    The progress speed weights follow from the preferred speeds, which are where the progress
    reward mu * v balances the cost r * v^2: v = mu / (2 r). The tunnel's half-width and the number
    of samples are not tuned.

    Args:
        values: The search variables by name.

    Returns:
        The overrides by name, JSON-serializable.
    """
    mu = values["mu"]
    r_v_theta = mu / (2 * values["v_pref"])
    # No extra weight if the slow speed is above the preferred speed
    r_v_theta_unrevealed = max(0.0, mu / (2 * values["v_slow"]) - r_v_theta)
    overrides = {name: values[name] for name in MPCC_PP_DIRECT}
    overrides |= {
        "r_du": [values["r_du_scale"]] * 4,
        "mu": mu,
        "r_v_theta": r_v_theta,
        "r_v_theta_unrevealed": r_v_theta_unrevealed,
    }
    return overrides


def mpcc_pp_default_values(params: MPCCPPParams | None = None) -> dict[str, float]:
    """The MPCC++ search variables of the controller's current defaults.

    Args:
        params: Parameters to read the variables from, the MPCC++ defaults if None.

    Returns:
        The search variables by name.
    """
    params = MPCCPPParams() if params is None else params
    weights = params.weights
    mu = weights["mu"]
    r_v_theta = weights["r_v_theta"]
    sampling = params.sampling
    return {
        "q_lag": weights["q_lag"],
        "q_contour_h": weights["q_contour_h"],
        "q_contour_v": weights["q_contour_v"],
        "q_rates_rp": weights["q_rates_rp"],
        # All four channels have the same weight
        "r_du_scale": float(weights["r_du"][0]),
        "mu": mu,
        "v_pref": mu / (2 * r_v_theta),
        "v_slow": mu / (2 * (r_v_theta + weights["r_v_theta_unrevealed"])),
        "w_obs": params.collision_weights["w_obs"],
        "w_crash": params.collision_weights["w_crash"],
        "a_lat": params.a_lat,
        "a_brake": params.a_brake,
        "w_gate_pass": params.collision_weights["w_gate_pass"],
        "horizon": float(params.horizon),
        "sigma_roll_pitch": sampling.sigma_roll_pitch,
        "sigma_thrust": sampling.sigma_thrust,
        "sigma_dv_theta": sampling.sigma_dv_theta,
        "target_ess": sampling.target_ess,
    }


MPCC_PP_SPACE = SearchSpace(
    "attitude_mppi_mpcc_pp.py", MPCC_PP_BOUNDS, mpcc_pp_overrides, mpcc_pp_default_values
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

# Search variables that are passed on to `ContouringParams.from_overrides` unchanged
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
    """Convert the PMM MPCC search variables to overrides, see `ContouringParams.from_overrides`.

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
        "q_nom": weights["q_nom"],
        "q_wp": weights["q_wp"],
        "q_lag": weights["q_lag"],
        # All four channels have the same weight
        "r_du_scale": float(weights["r_du"][0]),
        "mu": weights["mu"],
        "a_lat": params.a_lat,
        "a_brake": params.a_brake,
        "v_slow": params.limits.v_slow,
        "w_obs": params.collision_weights["w_obs"],
        "w_crash": params.collision_weights["w_crash"],
        "w_gate_pass": params.collision_weights["w_gate_pass"],
    }


MPCC_PMM_SPACE = SearchSpace(
    "attitude_mppi_mpcc_pmm.py", MPCC_PMM_BOUNDS, mpcc_pmm_overrides, mpcc_pmm_default_values
)

# MPCC++ search variables that the gate progress search leaves at the MPCC++ defaults: the tracking
# weights are set through tracking_scale instead, and the sparse gate pass reward is turned off
GP_UNTUNED = (*TRACKING_WEIGHTS, "w_gate_pass")

GP_BOUNDS = tuple(bound for bound in MPCC_PP_BOUNDS if bound.name not in GP_UNTUNED) + (
    Bound("w_gate_progress", 30.0, 3000.0, log=True),  # Reward per unit of gate progress
    # Factor on the MPCC++ lag and contour weights, below 1 so that the gate progress leads
    Bound("tracking_scale", 0.01, 0.3, log=True),
)


def gp_overrides(values: dict[str, float]) -> dict:
    """Convert the gate progress search variables to overrides, see `GateProgressParams`.

    The MPCC++ variables are converted as in `mpcc_pp_overrides`; those in GP_UNTUNED are left out,
    so they keep the MPCC++ defaults.

    Args:
        values: The search variables by name.

    Returns:
        The overrides by name, JSON-serializable.
    """
    pp_overrides = mpcc_pp_overrides(mpcc_pp_default_values() | values)
    overrides = {name: v for name, v in pp_overrides.items() if name not in GP_UNTUNED}
    overrides |= {
        "w_gate_progress": values["w_gate_progress"],
        "tracking_scale": values["tracking_scale"],
    }
    return overrides


def gp_values(params: GateProgressParams) -> dict[str, float]:
    """The gate progress search variables of the given parameters, without shape parameters.

    Args:
        params: Parameters of a gate progress controller.

    Returns:
        The search variables by name.
    """
    pp_values = mpcc_pp_default_values(params.pp)
    values = {name: v for name, v in pp_values.items() if name not in GP_UNTUNED}
    values |= {"w_gate_progress": params.w_gate_progress, "tracking_scale": params.tracking_scale}
    return values


def gp_tuned_default_values(overrides: dict, shape: str) -> dict[str, float]:
    """The search variables of a bare gate progress controller with tuned overrides.

    Args:
        overrides: The controller's `TUNED_OVERRIDES`.
        shape: Name of the controller's shape function, which has no parameter.

    Returns:
        The search variables by name.
    """
    return gp_values(GateProgressParams.from_overrides(overrides, shape, BARE_TRACKING_SCALE))


GP_LINEAR_SPACE = SearchSpace(
    "attitude_gp_linear.py",
    GP_BOUNDS,
    gp_overrides,
    partial(gp_tuned_default_values, GP_LINEAR_OVERRIDES, "linear"),
)

# The Cauchy shape adds its sharpness a, which sets h = 1 / (1 + a^2) at the previous gate
GP_CAUCHY_BOUNDS = (*GP_BOUNDS, Bound("shape_a", 1.5, 20.0, log=True))


def gp_cauchy_overrides(values: dict[str, float]) -> dict:
    """Convert the Cauchy gate progress search variables to overrides, see `gp_overrides`.

    Args:
        values: The search variables by name.

    Returns:
        The overrides by name, JSON-serializable.
    """
    return gp_overrides(values) | {"shape_a": values["shape_a"]}


def gp_cauchy_default_values() -> dict[str, float]:
    """The search variables of `attitude_gp_cauchy.py`'s defaults.

    Returns:
        The search variables by name.
    """
    params = GateProgressParams.from_overrides({}, "cauchy", BARE_TRACKING_SCALE)
    return gp_values(params) | {"shape_a": params.shape_a}


GP_CAUCHY_SPACE = SearchSpace(
    "attitude_gp_cauchy.py", GP_CAUCHY_BOUNDS, gp_cauchy_overrides, gp_cauchy_default_values
)


def gp_untuned_default_values(shape: str) -> dict[str, float]:
    """The search variables of a bare gate progress controller without tuned overrides.

    Args:
        shape: Name of the controller's shape function, which has no parameter.

    Returns:
        The search variables by name.
    """
    return gp_values(GateProgressParams.from_overrides({}, shape, BARE_TRACKING_SCALE))


GP_RATIONAL_SPACE = SearchSpace(
    "attitude_gp_rational.py",
    GP_BOUNDS,
    gp_overrides,
    partial(gp_tuned_default_values, GP_RATIONAL_OVERRIDES, "rational"),
)
GP_RATIONAL_CLIPPED_SPACE = SearchSpace(
    "attitude_gp_rational_clipped.py",
    GP_BOUNDS,
    gp_overrides,
    partial(gp_untuned_default_values, "rational_clipped"),
)

# Gate progress on the full MPCC++ cost: the tracking weights are tuned directly, and the sparse
# gate pass reward stays off
GP_PP_BOUNDS = tuple(bound for bound in MPCC_PP_BOUNDS if bound.name != "w_gate_pass") + (
    # Down to small values, where the gate progress only adds to the MPCC++ cost
    Bound("w_gate_progress", 3.0, 3000.0, log=True),
)


def gp_pp_overrides(values: dict[str, float]) -> dict:
    """Convert the search variables of gate progress on the full MPCC++ cost to overrides.

    The MPCC++ variables are converted as in `mpcc_pp_overrides`, without w_gate_pass.

    Args:
        values: The search variables by name.

    Returns:
        The overrides by name, JSON-serializable.
    """
    overrides = mpcc_pp_overrides(mpcc_pp_default_values() | values)
    del overrides["w_gate_pass"]
    return overrides | {"w_gate_progress": values["w_gate_progress"]}


def gp_pp_default_values(overrides: dict, shape: str) -> dict[str, float]:
    """The search variables of a gate progress controller on the full MPCC++ cost.

    Args:
        overrides: The controller's `TUNED_OVERRIDES`.
        shape: Name of the controller's shape function, which has no parameter.

    Returns:
        The search variables by name.
    """
    params = GateProgressParams.from_overrides(overrides, shape, 1.0)
    values = mpcc_pp_default_values(params.pp)
    del values["w_gate_pass"]
    return values | {"w_gate_progress": params.w_gate_progress}


def gp_pp_space(overrides: dict, shape: str) -> SearchSpace:
    """The search space of a gate progress controller on the full MPCC++ cost.

    Args:
        overrides: The controller's `TUNED_OVERRIDES`, which give the defaults.
        shape: Name of the shape function, which has no parameter.

    Returns:
        The search space for `attitude_gp_pp_<shape>.py`.
    """
    return SearchSpace(
        f"attitude_gp_pp_{shape}.py",
        GP_PP_BOUNDS,
        gp_pp_overrides,
        partial(gp_pp_default_values, overrides, shape),
    )


# Search spaces by the name the tuning script takes
SEARCH_SPACES = {
    "pp": MPCC_PP_SPACE,
    "pmm": MPCC_PMM_SPACE,
    "gp_linear": GP_LINEAR_SPACE,
    "gp_cauchy": GP_CAUCHY_SPACE,
    "gp_rational": GP_RATIONAL_SPACE,
    "gp_rational_clipped": GP_RATIONAL_CLIPPED_SPACE,
    "gp_pp_linear": gp_pp_space(GP_PP_LINEAR_OVERRIDES, "linear"),
    "gp_pp_rational": gp_pp_space(GP_PP_RATIONAL_OVERRIDES, "rational"),
    "gp_pp_gauss_rescaled": gp_pp_space(GP_PP_GAUSS_RESCALED_OVERRIDES, "gauss_rescaled"),
}
