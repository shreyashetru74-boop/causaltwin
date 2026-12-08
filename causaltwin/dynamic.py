"""
Continuous re-learning: the twin re-discovers the causal graph on a sliding
window, tracks how every edge and every lever's causal effect evolves, and
raises a *causal drift* alert when the mechanism of the plant changes -
even when nothing in the event log explains it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .discovery import DiscoveryConfig, discover
from .twin import CausalTwin


def rolling_twin(df: pd.DataFrame, actionable: dict, target: str = "failure",
                 window: int = 6000, stride: int = 2000, horizon: int = 20,
                 n_starts: int = 16, n_samples: int = 16, cfg: DiscoveryConfig | None = None,
                 progress=None) -> dict:
    snaps = []
    starts = list(range(0, len(df) - window + 1, stride))
    for k, s in enumerate(starts):
        w = df.iloc[s:s + window].reset_index(drop=True)
        g = discover(w, cfg)
        tw = CausalTwin(g, target=target, n_members=2).fit(w)
        haz = tw.hazard_series(w)
        cand = np.where(haz > np.nanquantile(haz, 0.85))[0]
        cand = cand[cand > 5]
        rng = np.random.default_rng(k)
        st = rng.choice(cand, min(n_starts, len(cand)), replace=False)
        scen, keys = [{}], []
        for v in actionable:
            for sgn in (-1, 1):
                scen.append({v: ("shift", sgn * 0.10)})
                keys.append(f"{v}{'+' if sgn > 0 else '-'}10%")
        risk = tw.simulate(tw.history_at(w, st), scen, horizon=horizon, n_samples=n_samples, seed=k)
        effects = {kk: float(1 - r.mean() / risk[0].mean()) for kk, r in zip(keys, risk[1:])}
        snaps.append({"start": s, "end": s + window, "edges": g.edges, "edge_set": g.edge_set(),
                      "effects": effects, "baseline_risk": float(risk[0].mean())})
        if progress:
            progress((k + 1) / len(starts), f"window {k + 1}/{len(starts)}")
    return {"snapshots": snaps, "drift": detect_drift(snaps, target)}


def detect_drift(snaps: list[dict], target: str, r_edge: float = 0.15,
                 eff_jump: float = 0.15) -> list[dict]:
    """Alert when the plant's causal mechanism changes between windows.
    STRUCTURE: a strong edge into the failure mechanism appears/disappears.
    EFFECT   : a beneficial lever's causal effect on risk shifts materially.
    POLICY   : the best lever (what operators should do) changes."""
    mech = {"motor_load", "tool_temp", "tool_stress", target}
    alerts = []
    for a, b in zip(snaps[:-1], snaps[1:]):
        added = [(e, round(b["edges"][e]["r"], 3)) for e in b["edge_set"] - a["edge_set"]
                 if e[1] in mech and abs(b["edges"][e]["r"]) >= r_edge]
        removed = [(e, round(a["edges"][e]["r"], 3)) for e in a["edge_set"] - b["edge_set"]
                   if e[1] in mech and abs(a["edges"][e]["r"]) >= r_edge]
        eff = [(k, round(a["effects"][k], 3), round(b["effects"][k], 3)) for k in b["effects"]
               if max(a["effects"][k], b["effects"][k]) > 0.05
               and abs(b["effects"][k] - a["effects"][k]) >= eff_jump]
        best_a = max(a["effects"], key=a["effects"].get)
        best_b = max(b["effects"], key=b["effects"].get)
        kinds = []
        if added or removed:
            kinds.append("STRUCTURE")
        if eff:
            kinds.append("EFFECT")
        if best_a != best_b:
            kinds.append("POLICY")
        if not kinds:
            continue
        sev = "high" if ("POLICY" in kinds or len(kinds) >= 2) else "medium"
        alerts.append({"window_end": b["end"], "kinds": kinds, "severity": sev,
                       "added": added, "removed": removed, "effect_changes": eff,
                       "best_lever_before": best_a, "best_lever_after": best_b})
    return alerts


# ---------------------------------------------------------------------------
# Fast drift detection: CUSUM on the twin's own structural-equation residuals
# ---------------------------------------------------------------------------
def one_step_residuals(twin: CausalTwin, df: pd.DataFrame) -> pd.DataFrame:
    """Standardised one-step prediction error of every structural equation."""
    X = df[twin.variables].values
    rows = np.arange(twin.tau_max, len(df))
    out = {}
    for v, m in twin.members[0].items():
        if m.binary:
            continue
        D = np.column_stack([X[rows - l, twin.idx[p]] for p, l in m.inputs])
        r = X[rows, twin.idx[v]] - m.predict(D)
        out[v] = r / (m.resid.std() + 1e-9)
    return pd.DataFrame(out, index=rows)


def cusum_monitor(z: pd.DataFrame, k: float = 0.5, h: float = 20.0, clip: float = 3.0) -> dict | None:
    """Two-sided CUSUM on each physical mechanism's standardised residuals.
    k = allowance (detects shifts of >= 2k sigma), h = alarm threshold.
    Returns the first alarm: which equation broke, when, and the estimated
    change point (last time the CUSUM statistic was zero)."""
    best = None
    for v in z.columns:
        x = np.clip(z[v].values, -clip, clip)  # robust to one-off outliers
        for sign in (1, -1):
            s, last_zero = 0.0, 0
            for i, val in enumerate(sign * x):
                s = max(0.0, s + val - k)
                if s == 0.0:
                    last_zero = i
                if s > h:
                    t_alarm = int(z.index[i])
                    if best is None or t_alarm < best["alarm_at"]:
                        best = {"mechanism": v, "direction": "up" if sign > 0 else "down",
                                "alarm_at": t_alarm, "change_point": int(z.index[last_zero])}
                    break
    return best


def online_drift(df: pd.DataFrame, actionable: dict, target: str = "failure", ref_rows: int = 5000,
                 min_relearn: int = 3000, cfg: DiscoveryConfig | None = None,
                 confirm: tuple = (100, 1200)) -> dict:
    """Stream the data through the twin. Monitor every structural equation
    with CUSUM; on alarm, cut the history at the estimated change point and
    re-learn the twin from post-change data only (once enough has arrived)."""
    segments, events, transients = [], [], []
    seg_start = 0
    pos = 0
    while True:
        ref = df.iloc[seg_start:seg_start + ref_rows].reset_index(drop=True)
        if len(ref) < ref_rows:
            break
        tw = CausalTwin(discover(ref, cfg), target=target, n_members=1).fit(ref)
        mon_from = seg_start + ref_rows
        z = one_step_residuals(tw, df.iloc[mon_from:].reset_index(drop=True))
        # monitor physics only: operator policies and weather are not plant mechanisms
        z = z[[c for c in z.columns if c not in actionable and c not in (cfg or DiscoveryConfig()).exogenous]]
        z.index = z.index + mon_from
        alarm, pos = None, 0
        while pos < len(z):
            cand = cusum_monitor(z.iloc[pos:])
            if cand is None:
                break
            # confirmation: a real mechanism change keeps the residuals shifted;
            # an excursion to the edge of the learned operating envelope does not
            a_i = z.index.get_loc(cand["alarm_at"])
            after = z[cand["mechanism"]].iloc[a_i + confirm[0]: a_i + confirm[1]].clip(-3, 3)
            # is the plant simply operating outside the envelope the twin learned?
            mech = tw.members[0][cand["mechanism"]]
            seg = df.iloc[cand["alarm_at"] - 50: cand["alarm_at"] + confirm[1]]
            outside = np.zeros(len(seg), dtype=bool)
            for par, _ in mech.inputs:
                if par == cand["mechanism"]:
                    continue  # its own state drifting is the symptom, not an excursion
                lo, hi = ref[par].quantile(0.01), ref[par].quantile(0.99)
                outside |= ((seg[par] < lo) | (seg[par] > hi)).values
            excursion = outside.mean() > 0.3
            if (not excursion and len(after) >= (confirm[1] - confirm[0]) // 2
                    and abs(after.mean()) >= 0.3):
                cand["confirmed_at"] = int(z.index[min(a_i + confirm[1], len(z) - 1)])
                cand["persistent_shift_sigma"] = round(float(after.mean()), 2)
                alarm = cand
                break
            transients.append({**cand, "kind": "operating-envelope excursion" if excursion
                               else "transient (not confirmed)"})
            pos = a_i + confirm[1]
        if alarm is None:
            break
        events.append({**alarm, "segment_start": seg_start,
                       "relearned_at": alarm["change_point"] + ref_rows})
        segments.append((seg_start, alarm["change_point"]))
        seg_start = alarm["change_point"]
        if len(df) - seg_start < max(min_relearn, ref_rows):
            break
    segments.append((seg_start, len(df)))
    return {"alarms": events, "segments": segments, "transients": transients}
