"""
CausalTwin REST API - plug the twin into a SCADA/MES, a maintenance app or
an alerting pipeline.

    uvicorn api:app --port 8000          # docs at http://localhost:8000/docs

Endpoints
  GET  /health                   status and model info
  GET  /graph                    current causal graph (edges, lags, strength, stability)
  POST /whatif                   {"actions": {"spindle_speed": -0.07}} -> predicted risk change + CI
  POST /recommend                {"target": 0.4} -> cheapest plans meeting the target
  POST /monitor                  {"rows": [{sensor: value, ...}, ...]} -> per-equation residuals,
                                 drift alarm, which physical relationship broke
  GET  /trace                    machine-readable decision trace of the current recommendation
"""
from __future__ import annotations

import os
import pickle

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from causaltwin.dynamic import one_step_residuals
from causaltwin.pipeline import RunConfig, run_pipeline
from causaltwin.recommend import _boot_ci, recommend
from causaltwin.simulator import ACTIONABLE

ART = os.path.join(os.path.dirname(os.path.abspath(__file__)), "artifacts", "pipeline.pkl")
app = FastAPI(title="CausalTwin API", version="2.1",
              description="Causal digital twin: why a system fails and the smallest fix.")
STATE: dict = {}


def state() -> dict:
    if not STATE:
        if os.path.exists(ART):
            with open(ART, "rb") as f:
                res = pickle.load(f)
        else:
            res = run_pipeline(RunConfig.fast(), log=lambda m: None)
        R = res["current"]
        tw, w = R["twin"], R["window_df"]
        cal = one_step_residuals(tw, w)
        STATE.update(res=res, R=R, twin=tw, window=w, mu=cal.mean(), sd=cal.std() + 1e-9,
                     history=tw.history_at(w, R["alert_starts"]))
    return STATE


class WhatIf(BaseModel):
    actions: dict[str, float] = Field(..., examples=[{"spindle_speed": -0.07}],
                                      description="relative change per lever, e.g. -0.07 = reduce by 7%")
    horizon: int = 20
    samples: int = 40


class Recommend(BaseModel):
    target: float = Field(0.4, ge=0.05, le=0.9, description="required relative risk reduction")


class Monitor(BaseModel):
    rows: list[dict[str, float]] = Field(..., description="consecutive 1-minute observations, oldest first")


@app.get("/health")
def health():
    S = state()
    return {"status": "ok", "variables": S["twin"].variables, "levers": list(ACTIONABLE),
            "window": [S["R"]["start"], S["R"]["end"]], "edges": len(S["R"]["graph"].edge_set())}


@app.get("/graph")
def graph():
    g = state()["R"]["graph"]
    return [{"cause": a, "effect": b, **e} for (a, b), e in g.edges.items() if a != b]


@app.post("/whatif")
def whatif(q: WhatIf):
    S = state()
    bad = [v for v in q.actions if v not in S["twin"].variables]
    if bad:
        raise HTTPException(400, f"unknown variables: {bad}")
    risk = S["twin"].simulate(S["history"], [{}, {v: ("shift", d) for v, d in q.actions.items()}],
                              horizon=q.horizon, n_samples=q.samples)
    (lo, hi), _ = _boot_ci(risk[1], risk[0], 0.0)
    return {"risk_before": float(risk[0].mean()), "risk_after": float(risk[1].mean()),
            "relative_reduction": float(1 - risk[1].mean() / risk[0].mean()), "ci90": [lo, hi],
            "per_alert_state_improved": float((risk[1].mean(1) < risk[0].mean(1)).mean())}


@app.post("/recommend")
def recommend_(q: Recommend):
    S = state()
    rec = recommend(S["twin"], S["history"], ACTIONABLE, target=q.target, n_samples=24)
    return {"baseline_risk": rec["baseline_risk"],
            "plans": [{"actions": p.actions, "label": p.label(), "cost": p.cost, "reduction": p.reduction,
                       "ci90": p.ci, "p_meets_target": p.prob_success} for p in rec["plans"]],
            "levers": rec["levers"]}


@app.post("/monitor")
def monitor(q: Monitor):
    S = state()
    df = pd.DataFrame(q.rows)
    missing = [v for v in S["twin"].variables if v not in df.columns]
    if missing:
        raise HTTPException(400, f"missing columns: {missing}")
    if len(df) < 3:
        raise HTTPException(400, "send at least 3 consecutive rows")
    z = (one_step_residuals(S["twin"], df[S["twin"].variables]) - S["mu"]) / S["sd"]
    phys = [c for c in z.columns if c not in ACTIONABLE and c not in ("ambient_temp", "material_hardness")]
    zz = z[phys].clip(-3, 3)
    shift = zz.mean()
    worst = shift.abs().idxmax()
    # one-sided CUSUM per equation (k=0.5, h=20) over the posted window
    alarm = {}
    for v in phys:
        for sgn in (1, -1):
            s_ = 0.0
            for x in sgn * zz[v].values:
                s_ = max(0.0, s_ + x - 0.5)
                if s_ > 20:
                    alarm[v] = "up" if sgn > 0 else "down"
                    break
    return {"rows": len(df), "mean_standardised_error": shift.round(3).to_dict(),
            "most_suspicious_equation": worst, "drift_alarm": bool(alarm), "broken_equations": alarm}


@app.get("/trace")
def trace():
    R = state()["R"]
    best = R["plans"][0] if R["plans"] else None
    return {"recommendation": best and {k: best[k] for k in ("actions", "cost", "risk_before", "risk_after",
                                                             "reduction", "ci", "prob_success")},
            "confidence": R["confidence"], "placebo": R["placebo"],
            "hidden_confounding": R.get("hidden_confounding"), "levers": R["recommendation"]["levers"]}
