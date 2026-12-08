"""
Run the complete CausalTwin pipeline from the command line.

    python run_demo.py            # full run (~1-2 min), writes artifacts/
    python run_demo.py --seed 11  # different plant history

Outputs (artifacts/):
    pipeline.pkl   cached results for the dashboard (instant start-up)
    results.json   all headline metrics
    report.md      human-readable benchmark report
    fig_*.png      figures for the README / slides
"""
from __future__ import annotations

import argparse
import json
import os
import pickle

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from causaltwin.pipeline import RunConfig, run_pipeline

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "artifacts")


def summarise(r: dict) -> dict:
    best = r["plans"][0] if r["plans"] else None
    return {
        "window": [r["start"], r["end"]],
        "graph_metrics": r["graph_metrics"],
        "correlation_graph_metrics": r["corr_graph_metrics"],
        "effect_accuracy": r["effect_accuracy"],
        "baseline_risk_pred": r["recommendation"]["baseline_risk"],
        "best_plan": None if best is None else {
            "action": best["label"], "cost": best["cost"],
            "predicted_reduction": best["reduction"], "ci90": best["ci"],
            "p_meets_target": best["prob_success"], "true_reduction": best["true_reduction"]},
        "all_plans_true_met_target": [p["true_meets_target"] for p in r["plans"]],
        "baselines_true_reduction_at_10pct": {k: {"choice": v["choice"],
                                                  "true_reduction": v["true_reduction_at_10pct"]}
                                              for k, v in r["baselines"].items()},
        "predictive_ml_auc": r["baselines"]["predictive_ml"]["auc"],
        "levers": r["recommendation"]["levers"],
        "lever_true": r["lever_true"],
        "confidence": r["confidence"],
        "placebo": r["placebo"],
        "split_half_gap": r["split_gap"],
        "narrative": r["narrative"],
        "incidents": [{"minute": i["abs_t"], "root_cause": i["root_cause"],
                       "top": [(c["variable"], round(c["attribution"], 3)) for c in i["causes"][:4]]}
                      for i in r["incidents"]],
    }


def figures(res: dict):
    plt.rcParams.update({"figure.dpi": 130, "font.size": 10})
    # 1. baselines
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, key, title in zip(axes, ["before", "current"], ["Before drift", "After drift"]):
        b = res[key]["baselines"]
        names = ["Correlation", "Predictive ML", "CausalTwin"]
        vals = [b[k]["true_reduction_at_10pct"] * 100 for k in ["correlation", "predictive_ml", "causal_twin"]]
        cols = ["#f59e0b", "#f59e0b", "#7c3aed"]
        ax.bar(names, vals, color=cols)
        for i, v in enumerate(vals):
            ax.text(i, v + (2 if v >= 0 else -9), f"{v:+.0f}%", ha="center", fontweight="bold")
        ax.axhline(0, color="k", lw=0.8)
        ax.set_ylim(min(vals + [0]) - 15, max(vals + [0]) + 12)
        ax.set_title(f"{title}: real effect of each method's advice", fontsize=10)
    axes[0].set_ylabel("true failure-risk reduction (%)  - higher is better")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_baselines.png"))
    plt.close(fig)
    # 2. predicted vs true
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    for key, c, lab in [("before", "#0891b2", "before drift"), ("current", "#7c3aed", "after drift")]:
        R = res[key]
        ks = list(R["lever_pred"])
        ax.scatter([R["lever_pred"][k] * 100 for k in ks], [R["lever_true"][k] * 100 for k in ks], c=c, s=50, label=lab)
    ax.plot([-100, 70], [-100, 70], "k:", lw=1)
    ax.set_xlabel("twin-predicted risk reduction (%)")
    ax.set_ylabel("true risk reduction (%)")
    ax.legend()
    ax.set_title("Interventional predictions vs ground truth")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_pred_vs_true.png"))
    plt.close(fig)
    # 3. drift timeline
    snaps = res["dynamic"]["snapshots"]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for k, c in [("spindle_speed-10%", "#7c3aed"), ("feed_rate-10%", "#0891b2"),
                 ("coolant_flow+10%", "#2563eb"), ("cabinet_fan+10%", "#9ca3af")]:
        ax.plot([s["end"] for s in snaps], [s["effects"][k] * 100 for s in snaps], "-o", c=c, lw=2, label=k)
    ax.axvline(res["config"]["regime_change_at"], color="#dc2626", ls="--", label="true mechanism change")
    for a in res["online"]["alarms"]:
        ax.axvline(a["alarm_at"], color="#f59e0b", ls=":", lw=2, label="CUSUM drift alarm")
    ax.set_xlabel("end of learning window (minute)")
    ax.set_ylabel("risk reduction (%)")
    ax.set_title("Causal effect of each lever, re-learned over time")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_drift.png"))
    plt.close(fig)


def report(summary: dict) -> str:
    L = ["# CausalTwin benchmark report", ""]
    for key, title in [("before", "Regime 1 (before drift)"), ("current", "Regime 2 (after drift)")]:
        s = summary[key]
        e = s["effect_accuracy"]
        gm, cm = s["graph_metrics"], s["correlation_graph_metrics"]
        L += [f"## {title}", "",
              f"- Causal graph: precision {gm['precision']}, recall {gm['recall']}, F1 **{gm['f1']}** "
              f"(correlation baseline F1 {cm['f1']}, {cm['fp']} false edges)",
              f"- Lever effects, predicted vs true: Pearson r **{e['pearson_r']:.3f}**, "
              f"MAE {e['mae_pct_points']:.1f} pp, direction correct {e['sign_accuracy'] * 100:.0f}% of material levers, "
              f"best lever predicted `{e['best_lever_pred']}` / true `{e['best_lever_true']}`"]
        if s["best_plan"]:
            b = s["best_plan"]
            L.append(f"- Recommended: **{b['action']}**: predicted -{b['predicted_reduction'] * 100:.0f}% "
                     f"(90% CI {b['ci90'][0] * 100:.0f}-{b['ci90'][1] * 100:.0f}%), "
                     f"**actual -{b['true_reduction'] * 100:.0f}%** on the ground-truth plant")
        L.append(f"- Plans meeting target on the real plant: {sum(s['all_plans_true_met_target'])}/"
                 f"{len(s['all_plans_true_met_target'])}")
        L.append("- Advice quality (true risk change for a 10% move):")
        for k, v in s["baselines_true_reduction_at_10pct"].items():
            L.append(f"    - {k}: `{v['choice']}` -> failure risk {-v['true_reduction'] * 100:+.0f}%")
        L.append(f"- Confidence score {s['confidence']['score'] if s['confidence'] else '-'}; placebo "
                 f"{'passed' if s['placebo']['passed'] else 'failed'}; split-half gap "
                 f"{s['split_half_gap'] * 100:.1f} pp")
        L += ["", "> " + s["narrative"].replace("\n\n", "\n>\n> "), ""]
    L += ["## Causal drift detection (CUSUM on structural-equation residuals)", ""]
    for a in summary.get("online_alarms", []):
        L.append(f"- change point minute {a['change_point']}, alarm at {a['alarm_at']} "
                 f"(delay {a['alarm_at'] - a['change_point']} min), broken equation `{a['mechanism']}`, "
                 f"persistent shift {a['persistent_shift_sigma']:+.2f} sigma")
    L += ["", "## Rolling-window effect alerts", ""]
    for a in summary["drift"]:
        L.append(f"- minute {a['window_end']}: {a['severity']} {a['kinds']} best lever "
                 f"{a['best_lever_before']} -> {a['best_lever_after']}")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--steps", type=int, default=24000)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    res = run_pipeline(RunConfig(seed=a.seed, n_steps=a.steps))
    with open(os.path.join(OUT, "pipeline.pkl"), "wb") as f:
        pickle.dump(res, f)
    summary = {"before": summarise(res["before"]), "current": summarise(res["current"]),
               "drift": res["dynamic"]["drift"], "runtime_s": res["runtime_s"],
               "online_alarms": res["online"]["alarms"],
               "online_transients": len(res["online"]["transients"]),
               "window_f1": [{"window": [s["start"], s["end"]], "regime": s["regime"],
                              "f1": s.get("metrics", {}).get("f1")} for s in res["dynamic"]["snapshots"]]}
    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump(summary, f, indent=2, default=lambda o: o if not isinstance(o, (np.floating, np.integer)) else o.item())
    figures(res)
    md = report(summary)
    with open(os.path.join(OUT, "report.md"), "w") as f:
        f.write(md)
    print("\n" + md)
    print(f"\nArtifacts written to {OUT}. Now run:  streamlit run app.py")


if __name__ == "__main__":
    main()
