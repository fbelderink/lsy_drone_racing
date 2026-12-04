"""Variants for `run.py`: overrides of the MPPI parameters, as in `config/controllers/*.toml`.

The long-horizon variants were measured before the merge of origin/dev's new defaults
(target_ess 0.01, gate_weight 5, obstacle_margin 0.05, disturbance estimate), and they override
only some of these keys, so their old results do not carry over.
"""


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
    # Both sides with target_ess 0.05 instead of 0.01, which causes crashes (JWS-18)
    "dev05": {"tree": "dev", "params": {"target_ess": 0.05}},
    "same05": {"params": {"target_ess": 0.05}},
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
