"""
Active experiment design: the twin knows what it doesn't know.

Observational data can only pin down a lever's effect as far as that lever
varied *independently* of everything else in the past. Operators move
coolant almost only in response to ambient temperature, so its own causal
effect rests on a small amount of independent variation.

For every lever the twin measures:
  * epistemic uncertainty - spread of the lever's effect across the
    bootstrap ensemble of structural models,
  * independent variation - how much the lever historically moved beyond
    what its own causes explain (residual std of its structural equation).
It then proposes the smallest SAFE experiment that would halve the
uncertainty: dither the lever +/-a in 10-minute blocks, with `a` the largest
step whose worst-case predicted risk increase in any block stays under
`max_risk_up` (the +a and -a blocks roughly cancel on average),
for the number of minutes that quadruples the information about the effect
(standard error of a regression slope ~ 1 / sqrt(sum of squared
independent variation)).
"""
from __future__ import annotations

import numpy as np


def lever_uncertainty(twin, history, actionable, delta=0.05, horizon=20, n_samples=40, seed=3):
    K = twin.n_members
    scen, keys = [{}], []
    for v in actionable:
        for s in (-1, 1):
            scen.append({v: ("shift", s * delta)})
            keys.append((v, s))
    risk = twin.simulate(history, scen, horizon=horizon, n_samples=n_samples, seed=seed)
    member = np.arange(n_samples) % K
    out = {}
    for (v, s), r in zip(keys, risk[1:]):
        per_member = [1 - r[:, member == k].mean() / risk[0][:, member == k].mean() for k in range(K)]
        out[(v, s)] = {"effect": float(1 - r.mean() / risk[0].mean()),
                       "epistemic_sd": float(np.std(per_member, ddof=1)),
                       "worst_member": float(min(per_member))}
    return out


def design(twin, window_df, history, actionable: dict, max_risk_up: float = 0.10,
           block: int = 10, horizon: int = 20, n_samples: int = 40,
           material_sd: float = 0.03, max_days: float = 3.0) -> dict:
    unc = lever_uncertainty(twin, history, actionable, horizon=horizon, n_samples=n_samples)
    m0 = twin.members[0]
    N = len(window_df)
    proposals = []
    for v in actionable:
        level = float(window_df[v].mean())
        indep_sd = float(np.std(m0[v].resid))                   # independent variation per minute
        sd_pp = max(unc[(v, 1)]["epistemic_sd"], unc[(v, -1)]["epistemic_sd"])
        # safety: largest dither (<=10%) whose harmful side keeps worst-case risk increase < max_risk_up
        harmful = min(unc[(v, 1)]["worst_member"], unc[(v, -1)]["worst_member"])   # most negative reduction at 5%
        per_pct = abs(harmful) / 5.0 if harmful < 0 else 0.0
        a_pct = float(np.clip(max_risk_up / per_pct, 0.5, 10.0)) if per_pct > 0 else 10.0
        a_abs = a_pct / 100 * level
        # minutes of dithering that quadruple the information (halve the SE)
        info_now = N * indep_sd ** 2
        minutes = 3 * info_now / max(a_abs ** 2, 1e-12)
        proposals.append({
            "lever": v, "effect_at_5pct": {"+": unc[(v, 1)]["effect"], "-": unc[(v, -1)]["effect"]},
            "epistemic_sd": sd_pp, "independent_variation": indep_sd / max(level, 1e-9),
            "dither_pct": round(a_pct, 1), "dither_abs": a_abs,
            "minutes_to_halve_uncertainty": float(minutes),
            "worst_case_risk_increase": float(per_pct * a_pct),
            "block_minutes": block,
        })
    # the experiment worth running: the most uncertain lever that is not irrelevant
    relevant = [p for p in proposals if max(abs(x) for x in p["effect_at_5pct"].values()) > 0.02
                or p["epistemic_sd"] > 0.02]
    feasible = [p for p in relevant if p["epistemic_sd"] > material_sd
                and p["minutes_to_halve_uncertainty"] <= max_days * 1440]
    pick = max(feasible or relevant or proposals, key=lambda p: p["epistemic_sd"])
    # worth running only if the uncertainty is material AND it can be resolved within max_days
    needed = pick["epistemic_sd"] > material_sd and pick["minutes_to_halve_uncertainty"] <= max_days * 1440
    if needed:
        verdict = (f"Run it: dither {pick['lever']} by +/-{pick['dither_pct']}% in {block}-minute blocks for "
                   f"{pick['minutes_to_halve_uncertainty'] / 60:.0f} h. The worst block raises risk by at most "
                   f"{pick['worst_case_risk_increase'] * 100:.1f}%, and it halves the uncertainty on its effect "
                   f"(now +/-{pick['epistemic_sd'] * 100:.1f} pp).")
    elif pick["epistemic_sd"] <= material_sd:
        verdict = (f"No experiment needed. Every lever's effect is already pinned down to within "
                   f"+/-{max(p['epistemic_sd'] for p in proposals) * 100:.1f} pp, because operators' past "
                   f"adjustments contain enough independent variation.")
    else:
        verdict = (f"{pick['lever']} is uncertain (+/-{pick['epistemic_sd'] * 100:.1f} pp), but a safe experiment would "
                   f"take {pick['minutes_to_halve_uncertainty'] / 1440:.0f} days. Collect more history instead.")
    return {"proposals": proposals, "recommended": pick, "experiment_needed": bool(needed), "verdict": verdict}


def validate(sim, truth, start: int, n_hist: int = 1500, seed: int = 5, n_boot: int = 5) -> dict:
    """Does the proposed experiment actually beat passive data collection?
    Learn a twin from `n_hist` minutes, let it design an experiment, then run
    the ground-truth plant for the experiment's duration twice - once with the
    dither, once passively - refit, and compare uncertainty and error of the
    lever's effect against the true effect."""
    import pandas as pd
    from .discovery import stability_select
    from .simulator import ACTIONABLE, VARIABLES
    from .twin import CausalTwin

    def fit(w):
        g = stability_select(w, n_boot=n_boot, seed=seed)
        tw = CausalTwin(g, n_members=5, seed=seed).fit(w)
        haz = tw.hazard_series(w)
        order = np.argsort(-np.nan_to_num(haz, nan=-1.0))       # highest-risk moments first
        c = order[order > 5][: max(25, len(w) // 7)]
        c = np.sort(np.random.default_rng(seed).choice(c, 25, replace=False))
        return tw, c

    w0 = truth[VARIABLES].iloc[start - n_hist:start].reset_index(drop=True)
    tw0, c0 = fit(w0)
    plan = design(tw0, w0, tw0.history_at(w0, c0), ACTIONABLE)
    p = plan["recommended"]
    lever, a = p["lever"], p["dither_pct"] / 100
    minutes = int(min(p["minutes_to_halve_uncertainty"], 3 * 1440))

    def run(dither: bool):
        rng = np.random.default_rng(seed + 1)
        state = {k: np.array([float(truth.iloc[start - 1][k])]) for k in truth.columns}
        rows = []
        for h in range(minutes):
            sign = 1 if (h // p["block_minutes"]) % 2 == 0 else -1
            shift = {lever: np.array([sign * a if dither else 0.0])}
            state = sim.step(state, start + h, rng, shift=shift)
            rows.append({k: float(state[k][0]) for k in VARIABLES})
        return pd.concat([w0, pd.DataFrame(rows)], ignore_index=True)

    out = {"lever": lever, "dither_pct": p["dither_pct"], "minutes": minutes, "verdict": plan["verdict"]}
    for name, dith in [("passive", False), ("experiment", True)]:
        w = run(dith)
        tw, c = fit(w)
        u = lever_uncertainty(tw, tw.history_at(w, c), {lever: ACTIONABLE[lever]})
        true = sim.true_intervention_risk(truth, list(c + start - n_hist), [{}, {lever: 0.05}, {lever: -0.05}],
                                          n_worlds=150)
        t_rr = {+1: 1 - true[:, 1].mean() / true[:, 0].mean(), -1: 1 - true[:, 2].mean() / true[:, 0].mean()}
        err = np.mean([abs(u[(lever, s)]["effect"] - t_rr[s]) for s in (1, -1)])
        out[name] = {"epistemic_sd": max(u[(lever, 1)]["epistemic_sd"], u[(lever, -1)]["epistemic_sd"]),
                     "effect_error_pp": float(err * 100)}
    u0 = lever_uncertainty(tw0, tw0.history_at(w0, c0), {lever: ACTIONABLE[lever]})
    out["before"] = {"epistemic_sd": max(u0[(lever, 1)]["epistemic_sd"], u0[(lever, -1)]["epistemic_sd"])}
    return out
