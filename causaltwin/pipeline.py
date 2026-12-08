"""
End-to-end CausalTwin pipeline:
  simulate/ingest -> rolling discovery + drift -> twin per regime ->
  recommendations -> explanations/refutations -> ground-truth validation.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass

import numpy as np

from .baselines import PredictiveBaseline, correlation_advice
from .discovery import (DiscoveryConfig, correlation_graph, discover, graph_metrics,
                        stability_select)
from .dynamic import one_step_residuals, online_drift, rolling_twin
from .explain import (confidence_score, confounding_penalty, hidden_confounder_check, narrative,
                      path_report, placebo_test)
from .experiment import design as design_experiment
from .impact import closed_loop
from .ingest import align_streams
from .recommend import recommend
from .simulator import ACTIONABLE, TARGET, VARIABLES, PlantParams, PlantSimulator, true_graph
from .twin import CausalTwin

UNITS = {"ambient_temp": "degC", "material_hardness": "HRC", "spindle_speed": "rpm",
         "feed_rate": "mm/min", "coolant_flow": "L/min", "cabinet_fan": "%",
         "motor_load": "%", "tool_temp": "degC", "tool_stress": "idx", "vibration": "mm/s",
         "power_draw": "kW", "failure": ""}


RCA_WINDOW = 120


@dataclass
class RunConfig:
    seed: int = 7
    n_steps: int = 24000
    regime_change_at: int = 14000
    window: int = 6000
    stride: int = 2000
    horizon: int = 20
    target_reduction: float = 0.40
    n_starts: int = 30
    n_samples: int = 40
    max_rows: int = 14000

    @classmethod
    def fast(cls) -> "RunConfig":
        """Lighter settings for small cloud machines (~2x faster)."""
        return cls(stride=4000, n_boot=5, n_starts=20, n_samples=24, max_rows=10000)
    n_boot: int = 10


def select_alert_states(twin, w, n, seed=0, q=0.85):
    """Moments where the twin detects elevated failure risk."""
    haz = twin.hazard_series(w)
    cand = np.where(haz > np.nanquantile(haz, q))[0]
    cand = cand[(cand > 5) & (cand < len(w) - 1)]
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(cand, min(n, len(cand)), replace=False)), haz


def analyse_window(name, sim, truth, df, start, end, regime, cfg: RunConfig, dcfg, log):
    w = df.iloc[start:end].reset_index(drop=True)
    t0 = time.time()
    g = stability_select(w, dcfg, n_boot=cfg.n_boot, seed=cfg.seed)
    log(f"[{name}] discovery + stability selection {time.time() - t0:.1f}s "
        f"(dropped {g.dropped_unstable}, recovered {g.recovered_stable})")
    twin = CausalTwin(g, target=TARGET, n_members=5, seed=cfg.seed).fit(w)
    starts, haz = select_alert_states(twin, w, cfg.n_starts, seed=cfg.seed)
    hist = twin.history_at(w, starts)
    current = w.iloc[starts].mean().to_dict()

    t0 = time.time()
    rec = recommend(twin, hist, ACTIONABLE, target=cfg.target_reduction, horizon=cfg.horizon,
                    n_samples=cfg.n_samples, seed=cfg.seed)
    log(f"[{name}] recommendation search {time.time() - t0:.1f}s")
    experiment = design_experiment(twin, w, hist, ACTIONABLE, horizon=cfg.horizon, n_samples=cfg.n_samples)

    # -------------------------------------------- ground-truth validation
    abs_starts = list(starts + start)
    lever_keys = [(v, s) for v in ACTIONABLE for s in (-1, 1)]
    shifts = [{}] + [{v: s * 0.10} for v, s in lever_keys]
    true = sim.true_intervention_risk(truth, abs_starts, shifts, horizon=cfg.horizon)
    true_rr = {f"{v}{'+' if s > 0 else '-'}": float(1 - true[:, i + 1].mean() / true[:, 0].mean())
               for i, (v, s) in enumerate(lever_keys)}
    pred_rr = {f"{l['lever']}{'+' if l['direction'] == 'increase' else '-'}": l["risk_reduction_at_10pct"]
               for l in rec["levers"]}
    keys = list(true_rr)
    p = np.array([pred_rr[k] for k in keys])
    t = np.array([true_rr[k] for k in keys])
    effect_acc = {"pearson_r": float(np.corrcoef(p, t)[0, 1]),
                  "mae_pct_points": float(np.mean(np.abs(p - t)) * 100),
                  # direction correct for every lever whose true effect is material (>5%)
                  "sign_accuracy": float(np.mean([np.sign(pp) == np.sign(tt)
                                                  for pp, tt in zip(p, t) if abs(tt) > 0.05])),
                  "n_material_levers": int(np.sum(np.abs(t) > 0.05)),
                  "best_lever_pred": keys[int(np.argmax(p))], "best_lever_true": keys[int(np.argmax(t))],
                  "true_baseline_risk": float(true[:, 0].mean())}

    plans_out = []
    if rec["plans"]:
        tr = sim.true_intervention_risk(truth, abs_starts, [{}] + [pl.actions for pl in rec["plans"]],
                                        horizon=cfg.horizon)
        for i, pl in enumerate(rec["plans"]):
            d = asdict(pl)
            d["label"] = pl.label()
            d["true_reduction"] = float(1 - tr[:, i + 1].mean() / tr[:, 0].mean())
            d["true_meets_target"] = d["true_reduction"] >= cfg.target_reduction
            plans_out.append(d)

    # -------------------------------------------------------- baselines
    ca = correlation_advice(w, list(ACTIONABLE), TARGET, cfg.horizon)
    pb = PredictiveBaseline(TARGET, cfg.horizon, cfg.seed).fit(w)
    pa = pb.advice(w.iloc[starts], list(ACTIONABLE), 0.10)
    best = rec["plans"][0] if rec["plans"] else None
    causal_lever = max(pred_rr, key=pred_rr.get)
    baselines = {
        "correlation": {"choice": f"{ca['lever']}{'+' if ca['direction'] > 0 else '-'}",
                        "rationale": ca["rationale"]},
        "predictive_ml": {"choice": f"{pa['lever']}{'+' if pa['direction'] > 0 else '-'}",
                          "auc": pb.auc, "claimed_reduction": pa["predicted_reduction"],
                          "whatif_table": {f"{v}{'+' if s > 0 else '-'}": r for (v, s), r in pa["table"].items()},
                          "importance": pb.importance},
        "causal_twin": {"choice": causal_lever},
    }
    for k in baselines:
        baselines[k]["true_reduction_at_10pct"] = true_rr[baselines[k]["choice"]]

    # ------------------------------------------- explanation & refutation
    paths = {v: path_report(g, v, TARGET) for v in ACTIONABLE}
    placebo = placebo_test(w.iloc[:4000], dcfg, seed=cfg.seed)
    split_gap = None
    if best is not None:
        half = len(w) // 2
        effs = []
        for a, b in [(0, half), (half, len(w))]:
            wh = w.iloc[a:b].reset_index(drop=True)
            gh = discover(wh, dcfg)
            th = CausalTwin(gh, target=TARGET, n_members=2).fit(wh)
            sh, _ = select_alert_states(th, wh, cfg.n_starts, seed=1)
            r = th.simulate(th.history_at(wh, sh), [{}, {v: ("shift", d) for v, d in best.actions.items()}],
                            horizon=cfg.horizon, n_samples=cfg.n_samples)
            effs.append(float(1 - r[1].mean() / r[0].mean()))
        split_gap = abs(effs[0] - effs[1])
    confounding = hidden_confounder_check(twin, w)
    conf = confidence_score(best, [p for v in best.actions for p in paths[v]], placebo["passed"],
                            split_gap) if best else None
    if conf is not None:
        pen = confounding_penalty(best.actions, paths, confounding)
        conf["components"]["hidden_confounding"] = round(pen, 3)
        conf["score"] = round(conf["score"] * pen, 1)
    story = narrative(best, paths, rec["levers"], ca["corr"], UNITS, current) if best else \
        "No plan within the allowed range reaches the target."

    found, truth_edges = g.edge_set(), true_graph(regime)
    gm = graph_metrics(found, truth_edges)
    cm = graph_metrics(correlation_graph(w), truth_edges)
    return {
        "name": name, "start": start, "end": end, "regime": regime,
        "graph": g, "twin": twin, "window_df": w, "alert_starts": starts, "hazard": haz,
        "current_state": current, "recommendation": rec, "plans": plans_out,
        "lever_pred": pred_rr, "lever_true": true_rr, "effect_accuracy": effect_acc,
        "baselines": baselines, "paths": paths, "placebo": placebo, "split_gap": split_gap,
        "confidence": conf, "narrative": story, "hidden_confounding": confounding,
        "experiment": experiment, "graph_metrics": gm, "corr_graph_metrics": cm,
        "true_edges": truth_edges,
    }


def incident_rca(res: dict, window: int = RCA_WINDOW, top: int = 3,
                 dcfg_exo=("ambient_temp", "material_hardness")) -> list[dict]:
    """Counterfactual root-cause analysis of real failures in the window."""
    w, twin, g = res["window_df"], res["twin"], res["graph"]
    fails = np.where(w[TARGET].values > 0)[0]
    fails = fails[fails > window + 5]
    haz = res["hazard"]
    # pick distinct, clearly-precursored incidents
    chosen = []
    for f in sorted(fails, key=lambda i: -np.nanmean(haz[i - 10:i])):
        if all(abs(f - c) > 300 for c in chosen):
            chosen.append(f)
        if len(chosen) >= top:
            break
    ancestors = sorted(v for v in g.ancestors(TARGET) if v != TARGET)
    out = []
    for f in sorted(chosen):
        rows = []
        for v in ancestors:
            typical = float(w[v].median())
            cf = twin.counterfactual(w, int(f), {v: ("set", typical)}, window=window)
            role = "lever" if v in ACTIONABLE else ("external" if v in dcfg_exo else "mechanism")
            rows.append({"variable": v, "role": role, "observed": float(w[v].iloc[f - 5:f].mean()),
                         "typical": typical, "p_fail_factual": cf["p_fail_factual"],
                         "p_fail_cf": cf["p_fail_cf"],
                         "attribution": cf["p_fail_factual"] - cf["p_fail_cf"]})
        rows.sort(key=lambda r: -r["attribution"])
        roots = [r for r in rows if r["role"] != "mechanism" and r["attribution"] > 0]
        out.append({"t": int(f), "abs_t": int(f + res["start"]), "causes": rows,
                    "root_cause": roots[0]["variable"] if roots else None})
    return out


def run_pipeline(cfg: RunConfig | None = None, log=print, progress=None) -> dict:
    cfg = cfg or RunConfig()
    T0 = time.time()
    sim = PlantSimulator(params=PlantParams(regime_change_at=cfg.regime_change_at), seed=cfg.seed)
    truth, sensors, events = sim.simulate(cfg.n_steps)
    df, ingest_report = align_streams(sensors, events)
    timestamps = df.index
    df = df[VARIABLES].reset_index(drop=True)
    log(f"ingested {len(sensors):,} sensor readings + {len(events):,} events -> {df.shape}")
    dcfg = DiscoveryConfig()

    t0 = time.time()
    dyn = rolling_twin(df, ACTIONABLE, TARGET, cfg.window, cfg.stride, cfg.horizon, cfg=dcfg,
                       progress=progress)
    for s in dyn["snapshots"]:
        reg = 1 if s["end"] <= cfg.regime_change_at else (2 if s["start"] >= cfg.regime_change_at else 0)
        s["regime"] = reg
        if reg:
            s["metrics"] = graph_metrics(s["edge_set"], true_graph(reg))
    log(f"rolling discovery over {len(dyn['snapshots'])} windows {time.time() - t0:.1f}s")

    # ---- fast drift detection on the twin's own equations (CUSUM)
    t0 = time.time()
    online = online_drift(df, ACTIONABLE, TARGET, cfg=dcfg)
    log(f"online CUSUM drift monitor {time.time() - t0:.1f}s: {online['alarms']}")
    # residual trace of the first reference twin, for the dashboard
    ref = df.iloc[:5000].reset_index(drop=True)
    tw_ref = CausalTwin(discover(ref, dcfg), target=TARGET, n_members=1).fit(ref)
    z = one_step_residuals(tw_ref, df)
    online["residuals"] = z[[c for c in z.columns if c not in ACTIONABLE and c not in dcfg.exogenous]]

    # ---- change-point-aware learning windows: learn each regime from ALL of
    # its data (up to `max_rows`), cut exactly at the detected change point
    cps = [a["change_point"] for a in online["alarms"]]
    cp = cps[-1] if cps else cfg.n_steps - cfg.window
    lo_before = max(0, (cps[-2] if len(cps) > 1 else 0), cp - cfg.max_rows)
    before = analyse_window("before_drift", sim, truth, df, lo_before, cp, 1, cfg, dcfg, log)
    now = analyse_window("current", sim, truth, df, max(cp, cfg.n_steps - cfg.max_rows), cfg.n_steps,
                         2, cfg, dcfg, log)
    for r in (before, now):
        r["incidents"] = incident_rca(r)
        t0 = time.time()
        r["closed_loop"] = closed_loop(sim, truth, r, r["baselines"]["correlation"]["choice"])
        log(f"[{r['name']}] closed-loop impact test {time.time() - t0:.1f}s")
    log(f"total {time.time() - T0:.1f}s")
    return {"config": asdict(cfg), "truth": truth, "sensors_sample": sensors.head(2000),
            "events": events, "data": df, "timestamps": timestamps, "ingest_report": ingest_report,
            "dynamic": dyn, "online": online, "before": before, "current": now, "runtime_s": time.time() - T0}
