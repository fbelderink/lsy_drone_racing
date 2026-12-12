"""Search spaces of the MPCC tunings: the unit cube mapped to controller parameters.

TuRBO works on the unit cube [0, 1]^d. Every dimension maps to one search variable, on a log scale
for weights. A `SearchSpace` holds the variables of one controller, how they become the controller's
parameter overrides (`config.controller.params`), and the controller's current values of them.

For MPCC++, two search variables are speeds instead of weights: the preferred progress speed
mu / (2 r_v_theta) and the preferred progress speed near an unrevealed gate, since the weights
themselves are tightly coupled to mu.

A search can start from another point than the controller's parameter file, see
`SearchSpace.with_start`. Its candidates are still complete overrides of the controller's file.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from lsy_drone_racing.control.attitude_mppi_mpcc_pmm import default_params as pmm_default_params
from lsy_drone_racing.control.attitude_mppi_mpcc_pp import default_params as pp_default_params
from lsy_drone_racing.control.attitude_mppi_mpcc_pp_spline_retuned import (
    PARAMS_FILE as PP_SPLINE_RETUNE_PARAMS_FILE,
)
from lsy_drone_racing.control.attitude_mppi_mpcc_pp_spline_tuned import (
    PARAMS_FILE as PP_SPLINE_PARAMS_FILE,
)
from lsy_drone_racing.control.mpcc.config import MPCCPPParams, load_params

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
        controller: Controller file name in `lsy_drone_racing/control/`.
        bounds: Range of every search variable, in the order of the unit cube's dimensions.
        to_overrides: Converts the search variables to the controller's parameter overrides,
            which must be JSON-serializable.
        default_values: Returns the search variables of the controller's current defaults.
        with_start: Builds the space for a search that starts from the parameters in a given file
            instead of the controller's defaults; None if the space does not support it.
        blocks: Names of the search variables of each block, for a search that tunes one block at
            a time (`scripts/tune_mpcc.py tune-alternating`); None if the space has no blocks.
    """

    controller: str
    bounds: tuple[Bound, ...]
    to_overrides: Callable[[dict[str, float]], dict]
    default_values: Callable[[], dict[str, float]]
    with_start: Callable[[Path], SearchSpace] | None = None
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


# The spline MPCC++ with fixed tunnel, obstacle, crash and gate weights: its cost parameters and its
# sampling parameters, tuned one block at a time
PP_SPLINE_RETUNE_BLOCKS = {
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
# Wider than `pp_spline`'s, whose tuned values lay near these upper ends
PP_SPLINE_RETUNE_RANGES = {"v_pref": (3.0, 30.0), "sigma_dv_theta": (1.0, 10.0)}
PP_SPLINE_RETUNE_BOUNDS = tuple(
    Bound(bound.name, *PP_SPLINE_RETUNE_RANGES[bound.name], bound.log)
    if bound.name in PP_SPLINE_RETUNE_RANGES
    else bound
    for name in PP_SPLINE_RETUNE_BLOCKS["cost"] + PP_SPLINE_RETUNE_BLOCKS["sampling"]
    for bound in PP_SPLINE_BOUNDS
    if bound.name == name
)
# Converted by `mpcc_pp_overrides` itself or scaled with the noise
PP_SPLINE_RETUNE_DIRECT = tuple(
    bound.name
    for bound in PP_SPLINE_RETUNE_BOUNDS
    if bound.name not in ("r_du_scale", "mu", "v_pref", "v_slow")
)


def pp_spline_retune_space() -> SearchSpace:
    """Search space of the spline MPCC++ with fixed collision weights, in two blocks.

    The penalties on what the sampling noise causes follow the noise, so that a change of the noise
    keeps their balance with the other costs: the roll and pitch command change weights and the
    roll and pitch rate weight scale with (sigma_roll_pitch of the file / sigma_roll_pitch)^2, the
    thrust command change weight with the same ratio of sigma_thrust. There is no yaw noise, so the
    yaw weight only follows r_du_scale.

    Returns:
        The search space, whose defaults are the parameters of the controller's file.
    """
    start = load_params(MPCCPPParams, PP_SPLINE_RETUNE_PARAMS_FILE)
    roll, pitch, yaw, thrust = start.weights.r_du

    def to_overrides(values: dict[str, float]) -> dict:
        rp_ratio = (start.sampling.sigma_roll_pitch / values["sigma_roll_pitch"]) ** 2
        thrust_ratio = (start.sampling.sigma_thrust / values["sigma_thrust"]) ** 2
        r_du_base = (roll * rp_ratio, pitch * rp_ratio, yaw, thrust * thrust_ratio)
        overrides = mpcc_pp_overrides(values, PP_SPLINE_RETUNE_DIRECT, r_du_base)
        return overrides | {"q_rates_rp": start.weights.q_rates_rp * rp_ratio}

    def default_values() -> dict[str, float]:
        values = mpcc_pp_default_values(start) | {"r_du_scale": 1.0}
        return {bound.name: values[bound.name] for bound in PP_SPLINE_RETUNE_BOUNDS}

    return SearchSpace(
        "attitude_mppi_mpcc_pp_spline_retuned.py",
        PP_SPLINE_RETUNE_BOUNDS,
        to_overrides,
        default_values,
        blocks=PP_SPLINE_RETUNE_BLOCKS,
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

SEARCH_SPACES = {
    "pp": MPCC_PP_SPACE,
    "pmm": MPCC_PMM_SPACE,
    "pp_spline": pp_spline_space(),
    "pp_spline_retune": pp_spline_retune_space(),
}
