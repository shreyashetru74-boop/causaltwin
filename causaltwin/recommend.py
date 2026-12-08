"""
Minimal-intervention recommendation engine.

Question answered: "what is the *smallest, cheapest* change to the
controllable parameters that brings the failure risk down by at least
`target` (e.g. 40%)?"

  1. Lever scan  - every actionable variable, both directions, a grid of
                   magnitudes, simulated in ONE batched twin roll-out with
                   common random numbers (paired comparison vs. baseline).
  2. Single-lever minimum - interpolate the smallest magnitude reaching
                   the target for each lever.
  3. Combinations - pairs of the most cost-efficient levers at small
                   magnitudes (two small nudges can beat one big change).
  4. Verify      - re-simulate the winning plans at their exact magnitude
                   with fresh random numbers; report bootstrap CIs.
Costs are operational (e.g. slowing the spindle costs throughput, more
coolant is cheap) and configurable.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np

GRID = [0.02, 0.04, 0.06, 0.08, 0.10, 0.15, 0.20, 0.25]


@dataclass
class Plan:
    actions: dict            # var -> signed relative change
    cost: float
    risk_before: float
    risk_after: float
    reduction: float         # relative risk reduction (0..1)
    ci: tuple                # (lo, hi) of reduction
    prob_success: float      # share of bootstrap resamples meeting the target
    meets_target: bool
    kind: str = "single"
    notes: list = field(default_factory=list)

    def label(self, units: dict | None = None) -> str:
        parts = []
        for v, d in self.actions.items():
            verb = "increase" if d > 0 else "reduce"
            parts.append(f"{verb} {v} by {abs(d) * 100:.1f}%")
        return " + ".join(parts)


def _rr(risk_s, risk_0):
    """Relative reduction of mean risk, paired over start states."""
    return 1.0 - risk_s.mean() / max(risk_0.mean(), 1e-12)


def _boot_ci(risk_s, risk_0, target, n_boot=400, seed=0):
    rng = np.random.default_rng(seed)
    a, b = risk_s.mean(axis=1), risk_0.mean(axis=1)   # per start state
    n = len(a)
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        vals.append(1.0 - a[i].mean() / max(b[i].mean(), 1e-12))
    vals = np.array(vals)
    return (float(np.percentile(vals, 5)), float(np.percentile(vals, 95))), float((vals >= target).mean())


def lever_scan(twin, history, actionable: dict, grid=GRID, horizon=20, n_samples=40, seed=1):
    scenarios, keys = [{}], [None]
    for v, (_, _, dirs) in actionable.items():
        for sgn in dirs:
            for g in grid:
                scenarios.append({v: ("shift", sgn * g)})
                keys.append((v, sgn * g))
    risk = twin.simulate(history, scenarios, horizon=horizon, n_samples=n_samples, seed=seed)
    base = risk[0]
    table = {}
    for k, r in zip(keys[1:], risk[1:]):
        table[k] = _rr(r, base)
    return base, table, risk, keys


def recommend(twin, history, actionable: dict, target: float = 0.4, horizon: int = 20,
              n_samples: int = 40, seed: int = 1, margin: float = 0.05) -> dict:
    """`margin`: search for plans that clear target+margin so the reported
    plan meets the target with high probability, not just on average."""
    goal = target + margin
    base, table, _, _ = lever_scan(twin, history, actionable, horizon=horizon,
                                   n_samples=n_samples, seed=seed)
    # ---- single-lever minimum magnitude (linear interpolation on the grid)
    singles = []
    for v, (_, w, dirs) in actionable.items():
        for sgn in dirs:
            prev_d, prev_r = 0.0, 0.0
            found = None
            for g in GRID:
                r = table[(v, sgn * g)]
                if r >= goal:
                    frac = (goal - prev_r) / max(r - prev_r, 1e-9)
                    found = prev_d + frac * (g - prev_d)
                    break
                prev_d, prev_r = g, r
            singles.append({"var": v, "dir": sgn, "min_delta": found,
                            "rr_at_10": table[(v, sgn * 0.10)],
                            "efficiency": table[(v, sgn * 0.10)] / (w * 10)})
    # ---- pairs of the most efficient levers
    eff = sorted([s for s in singles if s["rr_at_10"] > 0.02], key=lambda s: -s["efficiency"])
    best_dir = {}
    for s in eff:
        best_dir.setdefault(s["var"], s["dir"])
    top = list(best_dir.items())[:3]
    combo_scen, combo_keys = [{}], [None]
    small = [0.02, 0.04, 0.06, 0.08, 0.10]
    for (v1, s1), (v2, s2) in itertools.combinations(top, 2):
        for d1 in small:
            for d2 in small:
                combo_scen.append({v1: ("shift", s1 * d1), v2: ("shift", s2 * d2)})
                combo_keys.append({v1: s1 * d1, v2: s2 * d2})
    candidates = []
    for s in singles:
        if s["min_delta"] is not None:
            a = {s["var"]: s["dir"] * float(np.ceil(s["min_delta"] * 1000) / 1000)}
            candidates.append((a, "single"))
    if len(combo_scen) > 1:
        risk_c = twin.simulate(history, combo_scen, horizon=horizon, n_samples=n_samples, seed=seed)
        for k, r in zip(combo_keys[1:], risk_c[1:]):
            if _rr(r, risk_c[0]) >= goal:
                candidates.append((k, "combo"))

    def cost(a):
        return sum(actionable[v][1] * abs(d) * 100 for v, d in a.items())

    candidates.sort(key=lambda c: cost(c[0]))
    # keep the cheapest few, de-duplicated, then verify with fresh noise
    seen, shortlist = set(), []
    for a, kind in candidates:
        key = tuple(sorted(a))
        if key in seen:
            continue
        seen.add(key)
        shortlist.append((a, kind))
        if len(shortlist) >= 5:
            break
    plans = []
    if shortlist:
        scen = [{}] + [{v: ("shift", d) for v, d in a.items()} for a, _ in shortlist]
        risk_v = twin.simulate(history, scen, horizon=horizon, n_samples=n_samples * 2, seed=seed + 99)
        for (a, kind), r in zip(shortlist, risk_v[1:]):
            red = _rr(r, risk_v[0])
            ci, ps = _boot_ci(r, risk_v[0], target)
            plans.append(Plan(a, cost(a), float(risk_v[0].mean()), float(r.mean()), float(red),
                              ci, ps, red >= target * 0.95, kind))
    plans.sort(key=lambda p: (not p.meets_target, p.cost))

    # ---- lever verdicts at a common 10% magnitude
    verdicts = []
    for s in singles:
        r = s["rr_at_10"]
        verdict = "effective" if r >= 0.10 else ("harmful" if r <= -0.10 else
                                                 ("weak" if abs(r) >= 0.03 else "negligible"))
        verdicts.append({"lever": s["var"], "direction": "increase" if s["dir"] > 0 else "reduce",
                         "risk_reduction_at_10pct": r, "verdict": verdict,
                         "min_change_for_target": s["min_delta"]})
    return {"baseline_risk": float(base.mean()), "target": target, "plans": plans,
            "levers": verdicts, "scan": {f"{k[0]}{k[1]:+.2f}": v for k, v in table.items()}}
