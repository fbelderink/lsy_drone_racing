"""Parameters of the multi-agent MPPI racers (`MultiAgentMPPI`), by racer name.

Every entry is the `multi_agent` section of the MPPI config (`MultiAgentConfig`), with `enabled`
set by the racer. The rest of the MPPI's parameters are the single-agent defaults.
"""

C1 = {"collision_weight": 300.0, "contact_weight": 600.0, "behind_factor": 2.0}

MULTI_AGENT_VARIANTS: dict[str, dict] = {
    # multi-agent terms off: flies as the single-agent default, but plans the opponent too
    "ma_off": {},
    "ma_c1": C1,
    "ma_cv": {**C1, "opponent_samples": 0},
    "ma_na": {**C1, "opponent_avoids": False},
    "ma_na_rel": {**C1, "opponent_avoids": False, "rel_progress_weight": 150.0},
    "ma_cv_rel": {**C1, "opponent_samples": 0, "rel_progress_weight": 150.0},
}

SMALL = {"radius_xy": 0.22, "radius_up": 0.12, "radius_down": 0.3, "contact_xy": 0.18}
MULTI_AGENT_VARIANTS |= {
    "ma_cv_small": {**C1, **SMALL, "opponent_samples": 0},
    "ma_cv_small_g": {**C1, **SMALL, "opponent_samples": 0, "radius_growth": 0.1},
    "ma_cv_small_rel": {**C1, **SMALL, "opponent_samples": 0, "rel_progress_weight": 300.0},
    "ma_na_small": {**C1, **SMALL, "opponent_avoids": False},
}

BIG = {"radius_xy": 0.4, "radius_up": 0.25, "radius_down": 0.5, "contact_xy": 0.25}
MULTI_AGENT_VARIANTS |= {
    "ma_cv_g": {**C1, "opponent_samples": 0, "radius_growth": 0.1},
    "ma_cv_big": {**C1, **BIG, "opponent_samples": 0},
    "ma_cv_w2": {**C1, "opponent_samples": 0, "collision_weight": 600.0, "behind_factor": 3.0},
}

# Several hypotheses of the other drone (JWS-60) with the costs of `ma`: the opponent's MPPI,
# passive and blocking (h3), and constant velocity too (h4), combined by mean, max or CVaR
H3 = ["mppi", "passive", "blocking"]
MULTI_AGENT_VARIANTS |= {
    f"ma_{name}_{combine}": {**C1, "hypotheses": hypotheses, "combine": combine}
    for name, hypotheses in (("h3", H3), ("h4", [*H3, "cv"]))
    for combine in ("mean", "max", "cvar")
}

# Ablations: the passive hypothesis alone (the closest to `pd` and `rl`), and without blocking
MULTI_AGENT_VARIANTS |= {
    "ma_passive": {**C1, "hypotheses": ["passive"]},
    "ma_h2_mean": {**C1, "hypotheses": ["mppi", "passive"]},
    "ma_h2_max": {**C1, "hypotheses": ["mppi", "passive"], "combine": "max"},
}

# The hypotheses weighted by how well each predicted the other drone's last 0.5 s
MULTI_AGENT_VARIANTS |= {
    f"{name}_online": {**MULTI_AGENT_VARIANTS[f"{name}_mean"], "online_weights": True}
    for name in ("ma_h2", "ma_h3")
}

# The tuned racer: constant-velocity prediction of the other drone; with the opponent's MPPI
# (`ma_c1`) the ego expects the slower sparring drones to pull away and runs into them
MULTI_AGENT_VARIANTS["ma"] = MULTI_AGENT_VARIANTS["ma_cv"]
