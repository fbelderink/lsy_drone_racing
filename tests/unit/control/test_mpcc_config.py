from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import jax.numpy as jnp
import pytest
from ml_collections import ConfigDict
from omegaconf.errors import ConfigKeyError, MissingMandatoryValue

from lsy_drone_racing.control.attitude_mppi_mpcc_pmm import PARAMS_FILE
from lsy_drone_racing.control.mpcc.config import (
    ContouringParams,
    load_params,
    nest_overrides,
    parameter_paths,
    weights_dict,
)

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.unit
def test_parameter_paths_reach_into_the_sections():
    paths = parameter_paths(ContouringParams)
    assert paths["horizon"] == ("horizon",)
    assert paths["q_lag"] == ("weights", "q_lag")
    assert paths["v_slow"] == ("limits", "v_slow")
    assert paths["w_crash"] == ("collision", "w_crash")
    assert paths["n_samples"] == ("sampling", "n_samples")


@dataclass
class _Inner:
    x: float


@dataclass
class _Ambiguous:
    x: float
    inner: _Inner


@pytest.mark.unit
def test_parameter_paths_reject_repeated_names():
    with pytest.raises(ValueError, match="x"):
        parameter_paths(_Ambiguous)


@pytest.mark.unit
def test_nest_overrides_rounds_integers_and_converts_lists():
    nested = nest_overrides(ContouringParams, {"horizon": 33.4, "q_lag": 5, "r_du": (1, 2, 3, 4)})
    assert nested == {"horizon": 33, "weights": {"q_lag": 5.0, "r_du": [1.0, 2.0, 3.0, 4.0]}}
    assert isinstance(nested["weights"]["q_lag"], float)
    with pytest.raises(KeyError, match="unknown"):
        nest_overrides(ContouringParams, {"unknown": 1.0})


@pytest.mark.unit
def test_load_params_overrides_only_their_entries():
    defaults = load_params(ContouringParams, PARAMS_FILE)
    overrides = ConfigDict({"q_nom": 300.0, "v_slow": 3.0, "w_crash": 1000.0, "n_samples": 64})
    params = load_params(ContouringParams, PARAMS_FILE, overrides)
    assert params.weights.q_nom == 300.0
    assert params.weights.q_lag == defaults.weights.q_lag
    assert params.limits.v_slow == 3.0
    assert params.limits.v_max == defaults.limits.v_max
    assert params.collision.w_crash == 1000.0
    assert params.collision.w_obs == defaults.collision.w_obs
    assert params.sampling.n_samples == 64
    assert params.horizon == defaults.horizon


@pytest.mark.unit
def test_load_params_defaults_and_overrides_the_cooling():
    defaults = load_params(ContouringParams, PARAMS_FILE).sampling.cooling_schedule
    assert defaults.n_iterations == 1
    assert defaults.mode == "adaptive"
    overrides = ConfigDict({"n_iterations": 8.0, "cooling": "itac", "nu": 0.9})
    schedule = load_params(ContouringParams, PARAMS_FILE, overrides).sampling.cooling_schedule
    assert (schedule.n_iterations, schedule.mode, schedule.nu) == (8, "itac", 0.9)


@pytest.mark.unit
def test_load_params_rejects_incomplete_or_unknown_files(tmp_path: Path):
    text = PARAMS_FILE.read_text()
    incomplete = tmp_path / "incomplete.toml"
    incomplete.write_text(text.replace("horizon = 30", ""))
    with pytest.raises(MissingMandatoryValue):
        load_params(ContouringParams, incomplete)
    unknown = tmp_path / "unknown.toml"
    unknown.write_text("unknown = 1.0\n" + text)
    with pytest.raises(ConfigKeyError):
        load_params(ContouringParams, unknown)


@pytest.mark.unit
def test_weights_dict_keeps_scalars_and_makes_r_du_an_array():
    weights = weights_dict(load_params(ContouringParams, PARAMS_FILE).weights)
    assert isinstance(weights["q_lag"], float)
    assert weights["r_du"].shape == (4,)
    assert weights["r_du"].dtype == jnp.float32
