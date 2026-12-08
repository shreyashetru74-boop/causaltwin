"""
Confidence & explanation layer.

Every recommendation ships with:
  * the causal pathway(s) from the lever to failure, with the strength,
    lag and bootstrap stability of every edge on the way,
  * an effect confidence interval and the probability the plan meets target,
  * refutation tests (a placebo sensor that must NOT be found causal, and a
    split-half re-estimation that must agree),
  * a single 0-100 "causal confidence" score, and
  * a plain-English explanation plus a machine-readable JSON trace.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .discovery import CausalGraph, DiscoveryConfig, discover


def path_report(graph: CausalGraph, src: str, dst: str) -> list[dict]:
    out = []
    for p in graph.paths(src, dst):
        edges = [graph.edges[(a, b)] for a, b in zip(p[:-1], p[1:])]
        out.append({
            "path": p,
            "lag_total": int(sum(e["lag"] for e in edges)),
            "min_edge_confidence": float(min(e.get("confidence", 1.0) for e in edges)),
            "sign": int(np.prod([np.sign(e["r"]) for e in edges])),
            # strength of the channel: product of |partial correlations| x stability
            "strength": float(np.prod([abs(e["r"]) * e.get("confidence", 1.0) for e in edges])),
            "edges": [{"from": a, "to": b, "r": round(e["r"], 3), "lag": e["lag"],
                       "confidence": round(e.get("confidence", 1.0), 2)}
                      for (a, b), e in zip(zip(p[:-1], p[1:]), edges)],
        })
    return sorted(out, key=lambda d: -d["strength"])


def placebo_test(df: pd.DataFrame, cfg: DiscoveryConfig | None = None, seed: int = 0) -> dict:
    """Inject a fake AR(1) sensor (with realistic autocorrelation) and a
    shuffled copy of a real lever. Neither may be discovered as a cause."""
    rng = np.random.default_rng(seed)
    d = df.copy()
    e = np.zeros(len(d))
    for i in range(1, len(d)):
        e[i] = 0.95 * e[i - 1] + rng.standard_normal()
    d["placebo_sensor"] = e
    d["placebo_shuffled_coolant"] = rng.permutation(d["coolant_flow"].values) \
        if "coolant_flow" in d else rng.standard_normal(len(d))
    g = discover(d, cfg)
    bad = [e for e in g.edge_set() if e[0].startswith("placebo")]
    return {"passed": len(bad) == 0, "spurious_edges_from_placebos": bad}


def confidence_score(plan, paths: list[dict], placebo_ok: bool, split_gap: float | None) -> dict:
    lo, hi = plan.ci
    width = max(hi - lo, 0.0)
    path_conf = max([p["min_edge_confidence"] for p in paths], default=0.0)
    parts = {
        "graph_stability": path_conf,                       # 0..1
        "effect_precision": float(np.clip(1 - width / max(plan.reduction, 1e-6) / 2, 0, 1)),
        "target_probability": plan.prob_success,
        "refutations": (1.0 if placebo_ok else 0.4) *
                       (1.0 if split_gap is None else float(np.clip(1 - split_gap / 0.3, 0.3, 1))),
    }
    w = {"graph_stability": 0.3, "effect_precision": 0.2, "target_probability": 0.3, "refutations": 0.2}
    score = 100 * sum(parts[k] * w[k] for k in w)
    return {"score": round(score, 1), "components": {k: round(v, 3) for k, v in parts.items()}}


def narrative(plan, paths_by_lever: dict, levers: list[dict], corr: dict,
              units: dict | None = None, current: dict | None = None) -> str:
    lines = []
    acts = []
    for v, d in plan.actions.items():
        s = f"{'increasing' if d > 0 else 'reducing'} **{v}** by **{abs(d) * 100:.1f}%**"
        if current and v in current:
            s += f" ({current[v]:.1f} -> {current[v] * (1 + d):.1f}{' ' + units.get(v, '') if units else ''})"
        acts.append(s)
    joined = " and ".join(acts)
    lines.append(
        f"{joined[0].upper() + joined[1:]} is predicted to cut failure risk from "
        f"**{plan.risk_before * 100:.1f}%** to **{plan.risk_after * 100:.1f}%** per cycle "
        f"(-{plan.reduction * 100:.0f}%, 90% CI {plan.ci[0] * 100:.0f}% to {plan.ci[1] * 100:.0f}%).")
    for v in plan.actions:
        ps = paths_by_lever.get(v, [])
        if ps:
            chain = " -> ".join(ps[0]["path"])
            extra = f" (+{len(ps) - 1} weaker parallel path{'s' if len(ps) > 2 else ''})" if len(ps) > 1 else ""
            lines.append(f"Mechanism for {v}: `{chain}`{extra}; weakest link re-discovered in "
                         f"{ps[0]['min_edge_confidence'] * 100:.0f}% of bootstrap resamples.")
    neg = [l for l in levers if l["verdict"] == "negligible"]
    seen = set()
    for l in neg:
        if l["lever"] in seen:
            continue
        seen.add(l["lever"])
        c = corr.get(l["lever"])
        extra = f" even though it is correlated with failure (r = {c:+.2f})" if c is not None and abs(c) > 0.1 else ""
        lines.append(f"Changing **{l['lever']}** produces negligible improvement "
                     f"({l['risk_reduction_at_10pct'] * 100:+.1f}% at a 10% change){extra} - "
                     f"there is no causal path from it to failure.")
    return "\n\n".join(lines)


def hidden_confounder_check(twin, df: pd.DataFrame, r_flag: float = 0.1, alpha: float = 1e-3) -> dict:
    """Unmeasured common causes leave a fingerprint: in a correct causal
    model every equation's noise is independent, so the one-step residuals of
    two equations should be uncorrelated. A significant same-time residual
    correlation between X and Y means something we do not measure drives both
    (or an instantaneous effect we cannot orient). Effects involving that pair
    are flagged and their confidence is reduced."""
    from scipy import stats as st
    from .dynamic import one_step_residuals
    z = one_step_residuals(twin, df)
    cols = list(z.columns)
    C = np.corrcoef(z.values.T)
    n = len(z)
    flags = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            r = C[i, j]
            t = r * np.sqrt((n - 2) / max(1 - r * r, 1e-12))
            p = 2 * st.t.sf(abs(t), n - 2)
            if abs(r) >= r_flag and p < alpha:
                flags.append({"a": cols[i], "b": cols[j], "residual_corr": round(float(r), 3)})
    flags.sort(key=lambda f: -abs(f["residual_corr"]))
    return {"suspect_pairs": flags, "clean": len(flags) == 0}


def confounding_penalty(plan_actions: dict, paths_by_lever: dict, check: dict) -> float:
    """Multiplier (<=1) for a plan's confidence when a suspected hidden
    confounder touches the lever or any variable on its causal path."""
    if check["clean"]:
        return 1.0
    touched = set()
    for v in plan_actions:
        touched.add(v)
        for p in paths_by_lever.get(v, [])[:1]:
            touched.update(p["path"])
    worst = max([abs(f["residual_corr"]) for f in check["suspect_pairs"]
                 if f["a"] in touched and f["b"] in touched] or [0.0])
    return float(np.clip(1 - 2 * worst, 0.3, 1.0))
