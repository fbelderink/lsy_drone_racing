"""Variants for `run.py`: overrides of the MPPI parameters, as in `config/controllers/*.toml`.

The long-horizon variants were measured before the merge of origin/dev's new defaults
(target_ess 0.01, gate_weight 5, obstacle_margin 0.05, disturbance estimate), and they override
only some of these keys, so their old results do not carry over.

Since JWS-22 the defaults of this checkout are the long horizon of "w300p02"; the variants of
the old 0.6 s horizon therefore set it explicitly (`SHORT`).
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
                "gate_speed": 1.8,
                "margin": 0.2,
                **(grid or {}),
            },
            "planner": {"progress_ahead": 0.4},
            "costs": costs,
        }
    }


SAFE = {"progress_weight": 200.0, "gate_weight": 40.0, "obstacle_weight": 200.0}
SAFE |= {"gate_miss_weight": 600.0}

# The 0.6 s uniform grid with its costs, the defaults before JWS-22
SHORT = {
    "sigma_dt_exponent": 0.5,
    "grid": {
        "n_fine": 30,
        "min_length": 0.6,
        "max_length": 0.6,
        "n_lengths": 1,
        "n_gates": 1,
        "substep": 0.025,
        "gate_speed": 1.8,
        "margin": 0.2,
    },
    "planner": {"progress_ahead": 1.0},
}
SHORT_COSTS = {
    "progress_weight": 30.0,
    "progress_tau": 0.0,
    "miss_tau": 0.0,
    "gate_weight": 5.0,
    "obstacle_weight": 100.0,
    "gate_miss_weight": 300.0,
}

VARIANTS = {
    "dev": {"tree": "dev"},  # origin/dev as it is, flown from --dev_tree
    "same": {},  # this checkout with its defaults
    # Both sides with target_ess 0.05 instead of 0.01, which causes crashes (JWS-18)
    "dev05": {"tree": "dev", "params": {"target_ess": 0.05}},
    "same05": {"params": {**SHORT, "costs": SHORT_COSTS, "target_ess": 0.05}},
    # Best long horizon so far: two gates in view 100% of the time (32 unseen real_track seeds)
    "long_T3": long_horizon(3.0, grid={"gate_speed": 1.4, "margin": 0.3}, **SAFE),
    "long_T24": long_horizon(2.4, **SAFE),
    # Old horizon with the stronger crash penalties, the control for the long horizon
    "short_safe": {
        "params": {
            **SHORT,
            "costs": SHORT_COSTS
            | {"gate_weight": 40.0, "obstacle_weight": 200.0, "gate_miss_weight": 600.0},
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


# Lap-time sweep of long_T3 (JWS-22), starting from the values recommended in JWS-18 on both
# sides: target_ess 0.05 and gate_weight 20 (obstacle_margin 0.05 and the disturbance estimate are
# the defaults already). Names have no "_", as `run.py` collects results by "<name>_*.json".
def tuned(max_length: float = 3.0, rng_seed: int = 0, **changes: float) -> dict:
    """long_T3 with the JWS-18 values; `changes` are long_horizon arguments or costs."""
    costs = {**SAFE, "gate_weight": 20.0}
    v = long_horizon(max_length, grid={"gate_speed": 1.4, "margin": 0.3}, **{**costs, **changes})
    v["params"] |= {"target_ess": 0.05, "rng_seed": rng_seed}
    return v


VARIANTS["devrec"] = {"tree": "dev", "params": {"target_ess": 0.05, "costs": {"gate_weight": 20.0}}}
VARIANTS |= {
    "base": tuned(),
    "gate40": tuned(gate_weight=40.0),
    "w150": tuned(progress_weight=150.0),
    "w300": tuned(progress_weight=300.0),
    "w300crash": tuned(progress_weight=300.0, obstacle_weight=300.0, gate_miss_weight=900.0),
    "ptau02": tuned(progress_tau=0.2),
    "ptau045": tuned(progress_tau=0.45),
    "exp10": tuned(sigma_dt_exponent=1.0),
    "exp15": tuned(sigma_dt_exponent=1.5),
    "fine20": tuned(n_fine=20),
    "miss06": tuned(miss_tau=0.6),
    "miss10": tuned(miss_tau=1.0),
}
# Second round: the faster levers combined with the ones that finished more often
VARIANTS |= {
    "w250": tuned(progress_weight=250.0),
    "w300p02": tuned(progress_weight=300.0, progress_tau=0.2),
    "w400p02": tuned(progress_weight=400.0, progress_tau=0.2),
    "w300g40": tuned(progress_weight=300.0, gate_weight=40.0),
    "w300m10": tuned(progress_weight=300.0, miss_tau=1.0),
    "exp10p02": tuned(sigma_dt_exponent=1.0, progress_tau=0.2),
    "exp10g40": tuned(sigma_dt_exponent=1.0, gate_weight=40.0),
}
# Third round: around the fastest settings that still finished as often as dev
VARIANTS |= {
    "w250p02": tuned(progress_weight=250.0, progress_tau=0.2),
    "w300p015": tuned(progress_weight=300.0, progress_tau=0.15),
    "w300p025": tuned(progress_weight=300.0, progress_tau=0.25),
    "w350p02": tuned(progress_weight=350.0, progress_tau=0.2),
    "w300p02f12": tuned(progress_weight=300.0, progress_tau=0.2, n_fine=12),
    "w300p02e15": tuned(progress_weight=300.0, progress_tau=0.2, sigma_dt_exponent=1.5),
    "w300p02g40": tuned(progress_weight=300.0, progress_tau=0.2, gate_weight=40.0),
    "w300exp10p02": tuned(progress_weight=300.0, progress_tau=0.2, sigma_dt_exponent=1.0),
}


# Feedback sampling (JWS-28): offsets around a tracking controller in the rollouts, on top of the
# branch defaults (= w300p02). Names have no "_", as `run.py` collects results by "<name>_*.json".
def feedback(feedback_cfg: dict | None = None, costs: dict | None = None, **params: object) -> dict:
    """The defaults of d6ae965 with feedback sampling and the given overrides.

    The discounts and delta_decay of d6ae965 are set explicitly, so that these variants fly as they
    did in JWS-28 after the defaults changed to "fbT5D95".
    """
    old = {"discount_tau": 0.3, "progress_tau": 0.2, "miss_tau": 0.3}
    p = {"sampling": "feedback", "delta_decay": 1.0, **params, "costs": old | (costs or {})}
    if feedback_cfg:
        p["feedback"] = feedback_cfg
    return {"params": p}


VARIANTS |= {
    # The tracking controller alone: no noise and no memory; the hover sample still competes
    # (without the smoothness cost, which divides by sigma)
    "fbpi": feedback(
        n_samples=3, sigma=[0.0] * 4, delta_decay=0.0, costs={"smoothness_weight": 0.0}
    ),
    "fb": feedback(),
}
VARIANTS |= {"fbv2": feedback({"v_max": 2.0}), "fbv25": feedback({"v_max": 2.5})}

# Gains from a search of the tracking controller alone in the prediction model (max distance to
# the path after 0.3 s, over the first 2.5 s of real_track): A 0.06 m, B 0.06 m, C 0.09 m
GAINS = {
    "A": {
        "kp": [12.0, 12.0, 24.0],
        "kd": [5.0, 5.0, 7.5],
        "lookahead": 0.5,
        "v_max": 2.0,
        "max_tilt": 0.5,
    },
    "B": {
        "kp": [20.0, 20.0, 40.0],
        "kd": [8.0, 8.0, 12.0],
        "lookahead": 0.5,
        "v_max": 2.0,
        "max_tilt": 0.5,
    },
    "C": {
        "kp": [12.0, 12.0, 24.0],
        "kd": [5.0, 5.0, 7.5],
        "lookahead": 0.5,
        "v_max": 3.0,
        "max_tilt": 0.8,
    },
}
# The tracking controller alone: progress is the only cost, so the hover sample never wins
ONLY_PROGRESS = {"smoothness_weight": 0.0, "contouring_weight": 0.0, "gate_weight": 0.0}
ONLY_PROGRESS |= {"gate_miss_weight": 0.0, "obstacle_weight": 0.0}
for _g, _fc in GAINS.items():
    VARIANTS[f"fbpi{_g}"] = feedback(
        _fc, ONLY_PROGRESS, n_samples=3, sigma=[0.0] * 4, delta_decay=0.0
    )
    VARIANTS[f"fb{_g}"] = feedback(_fc)
# Sample count on the GPU (JWS-30), with the branch defaults otherwise. "cpu1024" is the current
# setting, flown on the CPU, and the reference. "nA<k>" keeps target_ess at its default 0.05 of
# 2^k samples; "nB<k>" sets it to about 51 effective samples, as 0.05 of 1024; "nC<k>" to about 200.
VARIANTS["cpu1024"] = {"env": {"JAX_PLATFORMS": "cpu"}}
for _k in (10, 12, 14, 15, 17):
    _n = 2**_k
    _gpu = {}  # the default device, the GPU in the gpu env (the simulator needs the CPU too)
    VARIANTS[f"nA{_k}"] = _gpu | {"params": {"n_samples": _n, "target_ess": 0.05}}
    VARIANTS[f"nB{_k}"] = _gpu | {"params": {"n_samples": _n, "target_ess": 51.2 / _n}}
    VARIANTS[f"nC{_k}"] = _gpu | {"params": {"n_samples": _n, "target_ess": 204.8 / _n}}
# Fixed fractions between A (5 %) and B/C at large counts: "f<permille x 10>k<k>", e.g. "f125k15"
# is target_ess 0.0125 at 2^15 samples
for _k in (10, 12, 14, 15, 17):
    for _f in (125, 250):
        VARIANTS[f"f{_f}k{_k}"] = {"params": {"n_samples": 2**_k, "target_ess": _f / 1e4}}

# Experiments of JWS-28 on top of the defaults of d6ae965 (16384 samples) with feedback sampling
# and its default gains (= "C"). "fbT<tau x 10>": all three discounts; "fbE<exp x 10>": noise
# exponent; "fbK0": no contouring cost; "fbD<decay x 100>": memory of the offsets.
VARIANTS |= {
    "fbT5": feedback(costs={"progress_tau": 0.5, "miss_tau": 0.5, "discount_tau": 0.5}),
    "fbT10": feedback(costs={"progress_tau": 1.0, "miss_tau": 1.0, "discount_tau": 1.0}),
    "fbE10": feedback(sigma_dt_exponent=1.0),
    "fbE15": feedback(sigma_dt_exponent=1.5),
    "fbK0": feedback(costs={"contouring_weight": 0.0}),
    "fbD95": feedback(delta_decay=0.95),
    "fbD0": feedback(delta_decay=0.0),
}


def _taus(t: float) -> dict:
    return {"progress_tau": t, "miss_tau": t, "discount_tau": t}


# Second round around fbT5, and open-loop sampling with the same discounts as its control
VARIANTS |= {
    "olT5": {"params": {"costs": _taus(0.5)}},
    "fbT4": feedback(costs=_taus(0.4)),
    "fbT7": feedback(costs=_taus(0.7)),
    "fbT5D95": feedback(costs=_taus(0.5), delta_decay=0.95),
    "fbT5E15": feedback(costs=_taus(0.5), sigma_dt_exponent=1.5),
    "fbT5K2": feedback(costs=_taus(0.5) | {"contouring_weight": 0.2}),
}

# Since JWS-28 the defaults are feedback sampling with the settings of "fbT5D95". "openloop" is the
# default before (d6ae965): open-loop sampling with its discounts.
VARIANTS["openloop"] = {
    "params": {
        "sampling": "open_loop",
        "delta_decay": 1.0,
        # since JWS-31 the defaults also change obstacle_weight and the gate margins, pinned here
        "costs": {"discount_tau": 0.3, "progress_tau": 0.2, "miss_tau": 0.3}
        | {"obstacle_weight": 200.0, "gate_margin": 0.0, "gate_margin_always": 0.0},
    }
}

# JWS-31: robustness and compute of feedback sampling, on top of the defaults of a19d5fd (fbT5D95).
# "basefb"/"baseol": a19d5fd itself (`--dev_tree`), feedback and open-loop, to check that the
# compute changes keep the flights. "sub<ms/10>": `grid.feedback_substep`, e.g. "sub08" = 0.08 s;
# "H<n>": horizon steps; "n8k": 8192 samples with ~205 effective samples.
VARIANTS["basefb"] = {"tree": "dev"}
VARIANTS["baseol"] = {
    "tree": "dev",
    "params": {
        "sampling": "open_loop",
        "delta_decay": 1.0,
        "costs": {"discount_tau": 0.3, "progress_tau": 0.2, "miss_tau": 0.3},
    },
}
for _s in (6, 8, 12):
    VARIANTS[f"sub{_s:02d}"] = {"params": {"grid": {"feedback_substep": _s / 100}}}
VARIANTS |= {
    "H24": {"params": {"horizon": 24}},
    "H20": {"params": {"horizon": 20}},
    "n8k": {"params": {"n_samples": 8192, "target_ess": 0.025}},
}

# Robustness sweep of JWS-31, one change each on top of the defaults (feedback, 0.04 s sub-steps)
VARIANTS |= {
    "v20": {"params": {"feedback": {"v_max": 2.0}}},
    "v25": {"params": {"feedback": {"v_max": 2.5}}},
    "alat5": {"params": {"feedback": {"a_lat_max": 5.0}}},
    "gw40": {"params": {"costs": {"gate_weight": 40.0}}},
    "miss900": {"params": {"costs": {"gate_miss_weight": 900.0}}},
    "obs300": {"params": {"costs": {"obstacle_weight": 300.0}}},
    "T45": {"params": {"costs": _taus(0.45)}},
    "T4": {"params": {"costs": _taus(0.4)}},
    "K6": {"params": {"costs": {"contouring_weight": 0.6}}},
    "K8": {"params": {"costs": {"contouring_weight": 0.8}}},
}
# Speed ramp of the tracking controller from the drone's current speed (`feedback.a_accel`)
VARIANTS |= {f"acc{_a}": {"params": {"feedback": {"a_accel": float(_a)}}} for _a in (3, 4, 6)}
# Combinations of the single changes that cost no lap time on 101-132: discounts 0.45 s,
# obstacle_weight 300, v_max 2.5 ("C1"); with gate_weight 40 ("C2") or contouring 0.6 ("C3")
_C1 = {"costs": _taus(0.45) | {"obstacle_weight": 300.0}, "feedback": {"v_max": 2.5}}
VARIANTS |= {
    "C1": {"params": _C1},
    "C2": {"params": _C1 | {"costs": _C1["costs"] | {"gate_weight": 40.0}}},
    "C3": {"params": _C1 | {"costs": _C1["costs"] | {"contouring_weight": 0.6}}},
}
# First-gate crashes (side post after a 90 degree turn at ~4 m/s): a margin around the gate frames
# ("gm<cm>"), and the pure-pursuit reference closer to the progress ("look<dm>", now 0.5 m)
VARIANTS |= {f"gm{_m:02d}": {"params": {"costs": {"gate_margin": _m / 100}}} for _m in (3, 6)}
VARIANTS |= {f"look{_l}": {"params": {"feedback": {"lookahead": _l / 10}}} for _l in (2, 3)}
# Since the margin applies only to gates whose true pose is not revealed yet ("gu<cm>"); the
# "gm" results above were measured with the margin on every gate
VARIANTS |= {f"gu{_m:02d}": {"params": {"costs": {"gate_margin": _m / 100}}} for _m in (3, 6, 10)}
# Combinations with the margin of unrevealed gates: "D1" = C1 + 3 cm, "D2" = obstacle_weight 300
# + 3 cm, "D3" = C1 + 6 cm
VARIANTS |= {
    "D1": {"params": _C1 | {"costs": _C1["costs"] | {"gate_margin": 0.03}}},
    "D2": {"params": {"costs": {"obstacle_weight": 300.0, "gate_margin": 0.03}}},
    "D3": {"params": _C1 | {"costs": _C1["costs"] | {"gate_margin": 0.06}}},
}
# Obstacle 2 after gate 1 is D1's main failure on 3000-3063: unrevealed obstacles inflated more
_D1 = VARIANTS["D1"]["params"]
VARIANTS |= {
    f"E{_i}": {"params": _D1 | {"costs": _D1["costs"] | {"obstacle_inflation": _i / 100}}}
    for _i in (75, 100)
}
