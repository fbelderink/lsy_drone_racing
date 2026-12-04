"""Variants for `run.py`: overrides of the MPPI parameters, as in `config/controllers/*.toml`.

The long-horizon variants were measured before the merge of origin/dev's new defaults
(target_ess 0.01, gate_weight 5, obstacle_margin 0.05, disturbance estimate), and they override
only some of these keys, so their old results do not carry over.
"""

import itertools


def long_horizon(
    max_length: float = 2.4,
    n_fine: int = 15,
    sigma_dt_exponent: float = 2.0,
    grid: dict | None = None,
    **costs: float,
) -> dict:
    """Geometric grid stretched to cover the gate after next, with the costs it was tested with."""
    costs = {"progress_tau": 0.3, "miss_tau": 0.3, "progress_weight": 100.0, **costs}
    return {
        "params": {
            "sigma_dt_exponent": sigma_dt_exponent,
            "grid": {
                "n_fine": n_fine,
                "min_length": 1.0,
                "max_length": max_length,
                "n_lengths": 15,
                "n_gates": 2,
                "substep": 0.04,
                **(grid or {}),
            },
            "planner": {"progress_ahead": 0.4},
            "costs": costs,
        }
    }


SAFE = {"progress_weight": 200.0, "gate_weight": 40.0, "obstacle_weight": 200.0}
SAFE |= {"gate_miss_weight": 600.0}

VARIANTS = {
    "dev": {"tree": "dev"},  # origin/dev as it is, flown from --dev_tree
    "same": {},  # this checkout with its defaults (0.6 s uniform grid)
    # Best long horizon so far: two gates in view 100% of the time (32 unseen real_track seeds)
    "long_T3": long_horizon(3.0, grid={"gate_speed": 1.4, "margin": 0.3}, **SAFE),
    "long_T24": long_horizon(2.4, **SAFE),
    # Old horizon with the stronger crash penalties, the control for the long horizon
    "short_safe": {
        "params": {
            "costs": {"gate_weight": 40.0, "obstacle_weight": 200.0, "gate_miss_weight": 600.0}
        }
    },
}


# Which of the dev defaults of 2026-12-03 changes the flights (JWS-18): all combinations of the four
# changes, flown by the unchanged dev code (`--dev_tree`). A name lists the changes that are on, the
# others are at their old values: "old" has none, "dev" above has all four. Names are joined with
# "+" because `run.py` collects results by the glob "<name>_*.json".
_OLD_NEW = {
    "ess": ({"target_ess": 0.05}, {"target_ess": 0.01}),
    "gate": ({"costs": {"gate_weight": 20.0}}, {"costs": {"gate_weight": 5.0}}),
    "margin": ({"costs": {"obstacle_margin": 0.03}}, {"costs": {"obstacle_margin": 0.05}}),
    "dist": ({"disturbance": {"alpha": 0.0}}, {"disturbance": {"alpha": 0.05}}),
}


def dev_defaults(*new: str) -> dict:
    """The dev tree with the changes named in `new` at their new values, all others at the old."""
    params: dict = {}
    for name, values in _OLD_NEW.items():
        for key, value in values[name in new].items():
            if isinstance(value, dict):
                params.setdefault(key, {}).update(value)
            else:
                params[key] = value
    return {"tree": "dev", "params": params}


for _k in range(len(_OLD_NEW)):
    for _new in itertools.combinations(_OLD_NEW, _k):
        VARIANTS["+".join(_new) or "old"] = dev_defaults(*_new)

# The same flights with other sampling noise, to tell a crash caused by a setting from a chance one
for _r in range(1, 10):
    for _name, _new in (("old", ()), ("dev", tuple(_OLD_NEW))) + tuple((n, (n,)) for n in _OLD_NEW):
        _v = dev_defaults(*_new)
        _v["params"]["rng_seed"] = _r
        VARIANTS[f"{_name}@r{_r}"] = _v
    for _name in _OLD_NEW:
        _v = dev_defaults(*(n for n in _OLD_NEW if n != _name))
        _v["params"]["rng_seed"] = _r
        VARIANTS[f"no-{_name}@r{_r}"] = _v
