"""
Real-world and stress benchmarks.

    python -m causaltwin.benchmarks.fetch   # once: downloads TEP + SKAB from GitHub (~20 MB)
    python run_benchmarks.py                # ~2-3 min -> artifacts/benchmarks.json + figures

1. Tennessee Eastman Process  - industrial standard, 52 variables, documented root causes
2. SKAB                       - real pump-testbed hardware, official leaderboard protocol
3. Stress tests               - hidden confounders, small data, noise, missing sensors
4. Scaling                    - discovery time / accuracy for 10-160 variables
5. Active experiments         - designed experiment vs passive data collection
"""
from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from causaltwin.benchmarks import scaling, skab, stress, tep
from causaltwin.benchmarks.fetch import ROOT, fetch

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "artifacts")


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


def main():
    os.makedirs(OUT, exist_ok=True)
    if not os.path.exists(os.path.join(ROOT, "tep", "d00.dat")):
        fetch()
    print("== Tennessee Eastman ==")
    t = tep.run()
    print("== SKAB ==")
    s = skab.run()
    print("== Stress tests ==")
    st = stress.run()
    print("== Scaling ==")
    sc = scaling.run()
    print("== Active experiment validation ==")
    from causaltwin.experiment import validate
    from causaltwin.simulator import PlantParams, PlantSimulator
    sim = PlantSimulator(params=PlantParams(regime_change_at=None), seed=7)
    truth, _, _ = sim.simulate(13000)
    ev = []
    for start in (3000, 5000, 7500, 9000, 10500, 12000):
        r = validate(sim, truth, start)
        ev.append({"start": start, "lever": r["lever"], "minutes": r["minutes"],
                   "passive_error_pp": r["passive"]["effect_error_pp"], "experiment_error_pp": r["experiment"]["effect_error_pp"],
                   "passive_sd": r["passive"]["epistemic_sd"], "experiment_sd": r["experiment"]["epistemic_sd"]})
        print(ev[-1], flush=True)
    res = _clean({"tep": t, "skab": s, "stress": st, "scaling": sc, "experiment_validation": ev})
    with open(os.path.join(OUT, "benchmarks.json"), "w") as f:
        json.dump(res, f, indent=2)

    # figure: SKAB vs leaderboard
    lb = dict(s["leaderboard"])
    lb["CausalTwin (ours)"] = (s["f1"], s["far"], s["mar"])
    items = sorted(lb.items(), key=lambda kv: kv[1][0])
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.barh([k for k, _ in items], [v[0] for _, v in items],
            color=["#7c3aed" if "ours" in k else "#9ca3af" for k, _ in items])
    for i, (_, v) in enumerate(items):
        ax.text(v[0] + 0.01, i, f"{v[0]:.2f}", va="center")
    ax.set_xlim(0, 1)
    ax.set_xlabel("F1 (outlier detection, test split)")
    ax.set_title("SKAB real-hardware benchmark vs published leaderboard")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_skab.png"), dpi=130)
    plt.close(fig)
    # figure: scaling
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ax.plot([r["variables"] for r in sc], [r["seconds"] for r in sc], "-o", color="#7c3aed", lw=2)
    for r in sc:
        ax.annotate(f"F1 {r['f1']:.2f}", (r["variables"], r["seconds"]), textcoords="offset points", xytext=(-10, 8), fontsize=8)
    ax.set_xlabel("number of variables")
    ax.set_ylabel("causal discovery time (s, 2 CPU cores)")
    ax.set_title("Scalability: random nonlinear lagged systems, 4,000 steps")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_scaling.png"), dpi=130)
    plt.close(fig)
    print("written artifacts/benchmarks.json, fig_skab.png, fig_scaling.png")


if __name__ == "__main__":
    main()
