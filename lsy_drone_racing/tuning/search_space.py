"""Search spaces of the MPCC tunings: the unit cube mapped to controller parameters.

TuRBO works on the unit cube [0, 1]^d. Every dimension maps to one search variable, on a log scale
for weights. A `SearchSpace` holds the variables of one controller, how they become the controller's
parameter overrides (`config.controller.params`), and the controller's current values of them.

For MPCC++ and the gate progress controllers, two search variables are speeds instead of weights:
the preferred progress speed mu / (2 r_v_theta) and the preferred progress speed near an
unrevealed gate, since the weights themselves are tightly coupled to mu.

A search can start from another point than the controller's parameter file, see
`SearchSpace.with_start`. Its candidates are still complete overrides of the controller's file.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any

import numpy as np

from lsy_drone_racing.control.attitude_mppi_mpcc_pmm import default_params as pmm_default_params
from lsy_drone_racing.control.attitude_mppi_mpcc_pp import default_params as pp_default_params
from lsy_drone_racing.control.attitude_mppi_mpcc_pp_spline_tuned import (
    PARAMS_FILE as PP_SPLINE_PARAMS_FILE,
)
from lsy_drone_racing.control.gate_progress.controller import load_gate_progress_params
from lsy_drone_racing.control.gate_progress.noref_controller import load_noref_params
from lsy_drone_racing.control.mpcc.config import CONFIG_DIR, MPCCPPParams, load_params

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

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
        controller: Controller file path relative to `lsy_drone_racing/control/`.
        bounds: Range of every search variable, in the order of the unit cube's dimensions.
        to_overrides: Converts the search variables to the controller's parameter overrides,
            which must be JSON-serializable.
        default_values: Returns the search variables of the controller's current defaults.
        with_start: Builds the space for a search that starts from the parameters in a given file
            instead of the controller's defaults; None if the space does not support it.
    """

    controller: str
    bounds: tuple[Bound, ...]
    to_overrides: Callable[[dict[str, float]], dict]
    default_values: Callable[[], dict[str, float]]
    with_start: Callable[[Path], SearchSpace] | None = None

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

# MPCC++ search variables that are passed on as overrides unchanged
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


def mpcc_pp_overrides(
    values: dict[str, float],
    direct: Sequence[str] = MPCC_PP_DIRECT,
    r_du_base: Sequence[float] = (1.0, 1.0, 1.0, 1.0),
) -> dict:
    """Convert the MPCC++ search variables to overrides, see `mpcc/config.load_params`.

    The progress speed weights follow from the preferred speeds, which are where the progress
    reward mu * v balances the cost r * v^2: v = mu / (2 r). The tunnel's half-width and the number
    of samples are not tuned.

    Args:
        values: The search variables by name.
        direct: The search variables that are passed on unchanged.
        r_du_base: Command change weights per channel that r_du_scale multiplies.

    Returns:
        The overrides by name, JSON-serializable.
    """
    mu = values["mu"]
    r_v_theta = mu / (2 * values["v_pref"])
    # No extra weight if the slow speed is above the preferred speed
    r_v_theta_unrevealed = max(0.0, mu / (2 * values["v_slow"]) - r_v_theta)
    overrides = {name: values[name] for name in direct}
    overrides |= {
        "r_du": [values["r_du_scale"] * float(base) for base in r_du_base],
        "mu": mu,
        "r_v_theta": r_v_theta,
        "r_v_theta_unrevealed": r_v_theta_unrevealed,
    }
    return overrides


def mpcc_pp_default_values(params: MPCCPPParams | None = None) -> dict[str, float]:
    """The MPCC++ search variables of the controller's current defaults.

    Args:
        params: Parameters to read the variables from, the MPCC++ controller's if None.

    Returns:
        The search variables by name.
    """
    params = pp_default_params() if params is None else params
    weights = params.weights
    mu = weights.mu
    r_v_theta = weights.r_v_theta
    sampling = params.sampling
    return {
        "q_lag": weights.q_lag,
        "q_contour_h": weights.q_contour_h,
        "q_contour_v": weights.q_contour_v,
        "q_rates_rp": weights.q_rates_rp,
        # All four channels have the same weight
        "r_du_scale": float(weights.r_du[0]),
        "mu": mu,
        "v_pref": mu / (2 * r_v_theta),
        "v_slow": mu / (2 * (r_v_theta + weights.r_v_theta_unrevealed)),
        "w_obs": params.collision.w_obs,
        "w_crash": params.collision.w_crash,
        "a_lat": params.a_lat,
        "a_brake": params.a_brake,
        "w_gate_pass": params.collision.w_gate_pass,
        "horizon": float(params.horizon),
        "sigma_roll_pitch": sampling.sigma_roll_pitch,
        "sigma_thrust": sampling.sigma_thrust,
        "sigma_dv_theta": sampling.sigma_dv_theta,
        "target_ess": sampling.target_ess,
    }


MPCC_PP_SPACE = SearchSpace(
    "attitude_mppi_mpcc_pp.py", MPCC_PP_BOUNDS, mpcc_pp_overrides, mpcc_pp_default_values
)

# Ranges that differ from MPCC++'s for the spline MPCC++, which starts from wider command noise
PP_SPLINE_RANGES = {
    "sigma_roll_pitch": (0.15, 1.0),  # The roll and pitch commands are limited to +-1 rad
    "sigma_thrust": (0.05, 0.4),
    "target_ess": (0.01, 0.15),
}
# The MPCC++ variables without the horizon, which is fixed. r_du_scale is a factor on the start's
# command change weights, whose channels differ.
PP_SPLINE_BOUNDS = tuple(
    Bound(bound.name, *PP_SPLINE_RANGES[bound.name], bound.log)
    if bound.name in PP_SPLINE_RANGES
    else bound
    for bound in MPCC_PP_BOUNDS
    if bound.name != "horizon"
)
PP_SPLINE_DIRECT = tuple(name for name in MPCC_PP_DIRECT if name != "horizon")


def pp_spline_space(start_file: Path = PP_SPLINE_PARAMS_FILE) -> SearchSpace:
    """Search space of the spline MPCC++, starting from the parameters in a file.

    The start's values of the search variables are the search's defaults, and its command change
    weights are the base that r_du_scale multiplies. All other parameters of the start file must
    equal those of the controller's file, since the candidates override only the search variables.

    Args:
        start_file: Parameter file to start from, the controller's own by default.

    Returns:
        The search space.

    Raises:
        ValueError: If the start file differs from the controller's file in a parameter that is not
            searched.
    """
    start = load_params(MPCCPPParams, start_file)
    r_du_base = tuple(start.weights.r_du)

    def to_overrides(values: dict[str, float]) -> dict:
        return mpcc_pp_overrides(values, PP_SPLINE_DIRECT, r_du_base)

    def default_values() -> dict[str, float]:
        values = mpcc_pp_default_values(start)
        del values["horizon"]
        return values | {"r_du_scale": 1.0}

    space = SearchSpace(
        "attitude_mppi_mpcc_pp_spline_tuned.py",
        PP_SPLINE_BOUNDS,
        to_overrides,
        default_values,
        with_start=pp_spline_space,
    )
    reproduced = load_params(MPCCPPParams, PP_SPLINE_PARAMS_FILE, to_overrides(default_values()))
    if not same_values(dataclasses.asdict(reproduced), dataclasses.asdict(start)):
        raise ValueError(
            f"{start_file} differs from {PP_SPLINE_PARAMS_FILE} in parameters that are not searched"
        )
    return space


def same_values(a: Any, b: Any, rel_tol: float = 1e-9) -> bool:
    """Whether two nested structures of dicts, lists and values are equal, floats up to rel_tol.

    Args:
        a: The first structure.
        b: The second structure.
        rel_tol: Relative tolerance of floats, for values that went through a conversion.

    Returns:
        True if both have the same structure and values.
    """
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same_values(a[k], b[k], rel_tol) for k in a)
    if isinstance(a, list | tuple) and isinstance(b, list | tuple):
        return len(a) == len(b) and all(same_values(x, y, rel_tol) for x, y in zip(a, b))
    if isinstance(a, float) or isinstance(b, float):
        return math.isclose(a, b, rel_tol=rel_tol)
    return a == b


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

# Gate progress with small lag and contour weights: those and the sparse gate pass reward are not
# tuned, so they keep the values of the controller's parameter file
GP_UNTUNED = ("q_lag", "q_contour_h", "q_contour_v", "w_gate_pass")
GP_BOUNDS = tuple(bound for bound in MPCC_PP_BOUNDS if bound.name not in GP_UNTUNED) + (
    Bound("w_gate_progress", 30.0, 3000.0, log=True),  # Reward per unit of gate progress
    # Factor on the MPCC++ lag and contour weights, below 1 so that the gate progress leads
    Bound("tracking_scale", 0.01, 0.3, log=True),
)


def gp_overrides(values: dict[str, float]) -> dict:
    """Convert the gate progress search variables to overrides, see `mpcc/config.load_params`.

    The MPCC++ variables are converted as in `mpcc_pp_overrides`; those in GP_UNTUNED are left out.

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


def gp_default_values(controller: str) -> dict[str, float]:
    """The search variables of a gate progress controller with small lag and contour weights.

    Args:
        controller: Name of the controller's file and parameter file, without extension.

    Returns:
        The search variables by name.
    """
    params = load_gate_progress_params(CONFIG_DIR / f"{controller}.toml")
    pp_values = mpcc_pp_default_values(params)
    values = {name: v for name, v in pp_values.items() if name not in GP_UNTUNED}
    values |= {"w_gate_progress": params.w_gate_progress, "tracking_scale": params.tracking_scale}
    return values


def gp_space(controller: str) -> SearchSpace:
    """The search space of a gate progress controller with small lag and contour weights.

    Args:
        controller: Name of the controller's file in `control/gate_progress/` and of its
            parameter file in `config/controllers/`, without extension.

    Returns:
        The search space.
    """
    return SearchSpace(
        f"gate_progress/{controller}.py",
        GP_BOUNDS,
        gp_overrides,
        partial(gp_default_values, controller),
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


def gp_pp_default_values(controller: str) -> dict[str, float]:
    """The search variables of a gate progress controller on the full MPCC++ cost.

    Args:
        controller: Name of the controller's file and parameter file, without extension.

    Returns:
        The search variables by name.
    """
    params = load_gate_progress_params(CONFIG_DIR / f"{controller}.toml")
    values = mpcc_pp_default_values(params)
    del values["w_gate_pass"]
    return values | {"w_gate_progress": params.w_gate_progress}


def gp_pp_space(controller: str) -> SearchSpace:
    """The search space of a gate progress controller on the full MPCC++ cost.

    Args:
        controller: Name of the controller's file in `control/gate_progress/` and of its
            parameter file in `config/controllers/`, without extension.

    Returns:
        The search space.
    """
    return SearchSpace(
        f"gate_progress/{controller}.py",
        GP_PP_BOUNDS,
        gp_pp_overrides,
        partial(gp_pp_default_values, controller),
    )


# Gate progress without a reference path or tunnel: only the reward, the collision and smoothness
# costs and the sampling are left to tune
GP_NOREF_BOUNDS = (
    Bound("w_gate_progress", 30.0, 3000.0, log=True),  # Reward per unit of gate progress
    Bound("w_crash", 100.0, 30_000.0, log=True),
    Bound("w_obs", 3.0, 3000.0, log=True),
    Bound("q_rates_rp", 1e-3, 1.0, log=True),
    Bound("r_du_scale", 0.1, 10.0, log=True),  # Weight of all four command changes
    # Up to longer horizons than MPCC++: no reference looks ahead for the drone
    Bound("horizon", 25.0, 60.0, log=False),  # Planning steps, rounded
    Bound("sigma_roll_pitch", 0.15, 0.75, log=False),  # Roll and pitch command noise in rad
    Bound("sigma_thrust", 0.05, 0.25, log=False),  # Thrust command noise in N
    Bound("target_ess", 0.01, 0.2, log=True),  # Fraction of samples that effectively count
)


def gp_noref_overrides(values: dict[str, float]) -> dict:
    """Convert the search variables of a gate progress controller without a reference.

    Args:
        values: The search variables by name.

    Returns:
        The overrides by name, JSON-serializable.
    """
    direct = (bound.name for bound in GP_NOREF_BOUNDS if bound.name != "r_du_scale")
    overrides = {name: values[name] for name in direct}
    return overrides | {"r_du": [values["r_du_scale"]] * 4}


def gp_noref_default_values(controller: str) -> dict[str, float]:
    """The search variables of a gate progress controller without a reference.

    Args:
        controller: Name of the controller's file and parameter file, without extension.

    Returns:
        The search variables by name.
    """
    params = load_noref_params(CONFIG_DIR / f"{controller}.toml")
    return {
        "w_gate_progress": params.w_gate_progress,
        "w_crash": params.collision.w_crash,
        "w_obs": params.collision.w_obs,
        "q_rates_rp": params.weights.q_rates_rp,
        # All four channels have the same weight
        "r_du_scale": float(params.weights.r_du[0]),
        "horizon": float(params.horizon),
        "sigma_roll_pitch": params.sampling.sigma_roll_pitch,
        "sigma_thrust": params.sampling.sigma_thrust,
        "target_ess": params.sampling.target_ess,
    }


def gp_noref_space(controller: str) -> SearchSpace:
    """The search space of a gate progress controller without a reference.

    Args:
        controller: Name of the controller's file in `control/gate_progress/` and of its
            parameter file in `config/controllers/`, without extension.

    Returns:
        The search space.
    """
    return SearchSpace(
        f"gate_progress/{controller}.py",
        GP_NOREF_BOUNDS,
        gp_noref_overrides,
        partial(gp_noref_default_values, controller),
    )


# Search spaces by the name the tuning script takes
SEARCH_SPACES = {
    "pp": MPCC_PP_SPACE,
    "pmm": MPCC_PMM_SPACE,
    "pp_spline": pp_spline_space(),
    "gp_linear": gp_space("attitude_gp_linear"),
    "gp_rational": gp_space("attitude_gp_rational"),
    "gp_pp_linear": gp_pp_space("attitude_gp_pp_linear"),
    "gp_pp_rational": gp_pp_space("attitude_gp_pp_rational"),
    "gp_pp_gauss_rescaled": gp_pp_space("attitude_gp_pp_gauss_rescaled"),
    "gp_noref_linear": gp_noref_space("attitude_gp_noref_linear"),
    "gp_noref_rational": gp_noref_space("attitude_gp_noref_rational"),
    "gp_noref_gauss_rescaled": gp_noref_space("attitude_gp_noref_gauss_rescaled"),
}
