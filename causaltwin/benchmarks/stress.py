"""
Stress tests: how does the twin behave when its assumptions are violated?

  * hidden confounder  - ambient temperature (drives coolant AND tool
                          temperature) is removed from the data
  * hidden driver      - material hardness is removed
  * small data         - only 2,000 minutes (~1.4 days) to learn from
  * noisy sensors      - +10% Gaussian measurement noise on every sensor
  * missing sensor     - the tool-stress sensor is unavailable

For each: graph accuracy (on the variables that remain), accuracy of the
predicted lever effects against the ground-truth plant, whether the best
lever is still right, and whether the hidden-confounder alarm fires.

    python -m causaltwin.benchmarks.stress
"""
from __future__ import annotations

import time

import numpy as np

from ..discovery import DiscoveryConfig, graph_metrics, stability_select
from ..explain import hidden_confounder_check
from ..ingest import align_streams
from ..simulator import ACTIONABLE, VARIABLES, PlantParams, PlantSimulator, true_graph
from ..twin import CausalTwin

SCENARIOS = {
    "baseline": {},
    "hidden confounder (ambient_temp)": {"drop": ["ambient_temp"]},
    "hidden driver (material_hardness)": {"drop": ["material_hardness"]},
    "small data (2,000 min)": {"rows": 2000},
    "noisy sensors (+10% noise)": {"noise": 0.10},
    "missing sensor (tool_stress)": {"drop": ["tool_stress"]},
}


def run(seed: int = 7, verbose: bool = True, start: int = 6000, end: int = 14000) -> dict:
    sim = PlantSimulator(params=PlantParams(regime_change_at=None), seed=seed)
    truth, sensors, events = sim.simulate(end)
    df, _ = align_streams(sensors, events)
    df = df[VARIABLES].reset_index(drop=True)
    keys = [(v, s) for v in ACTIONABLE for s in (-1, 1)]
    out = {}
    for name, sc in SCENARIOS.items():
        t0 = time.time()
        a = end - sc.get("rows", end - start)
        w = df.iloc[a:end].reset_index(drop=True).drop(columns=sc.get("drop", []))
        if sc.get("noise"):
            rng = np.random.default_rng(seed)
            for c in w.columns:
                if c != "failure":
                    w[c] = w[c] + rng.normal(0, sc["noise"] * w[c].std(), len(w))
        exo = tuple(v for v in ("ambient_temp", "material_hardness") if v in w.columns)
        cfg = DiscoveryConfig(exogenous=exo)
        g = stability_select(w, cfg, n_boot=6, seed=seed)
        tw = CausalTwin(g, n_members=3, seed=seed).fit(w)
        haz = tw.hazard_series(w)
        cand = np.where(haz > np.nanquantile(haz, 0.85))[0]
        cand = cand[(cand > 5)]
        starts = np.sort(np.random.default_rng(seed).choice(cand, min(25, len(cand)), replace=False))
        scen = [{}] + [{v: ("shift", s * 0.1)} for v, s in keys]
        r = tw.simulate(tw.history_at(w, starts), scen, n_samples=30)
        pred = np.array([1 - x.mean() / r[0].mean() for x in r[1:]])
        tr = sim.true_intervention_risk(truth, list(starts + a), [{}] + [{v: s * 0.1} for v, s in keys],
                                        n_worlds=150)
        true = 1 - tr[:, 1:].mean(0) / tr[:, 0].mean()
        kept = set(w.columns)
        tg = {e for e in true_graph(1) if e[0] in kept and e[1] in kept}
        conf = hidden_confounder_check(tw, w)
        names = [f"{v}{'+' if s > 0 else '-'}" for v, s in keys]
        out[name] = {
            "graph_f1": graph_metrics(g.edge_set(), tg)["f1"],
            "effect_r": round(float(np.corrcoef(pred, true)[0, 1]), 3),
            "effect_mae_pp": round(float(np.abs(pred - true).mean() * 100), 1),
            "best_lever_pred": names[int(np.argmax(pred))], "best_lever_true": names[int(np.argmax(true))],
            "best_lever_correct": bool(np.argmax(pred) == np.argmax(true)),
            "confounder_alarm": conf["suspect_pairs"][:3],
            "worst_lever_error": {names[i]: (round(float(pred[i]), 3), round(float(true[i]), 3))
                                  for i in [int(np.argmax(np.abs(pred - true)))]},
            "seconds": round(time.time() - t0, 1),
        }
        if verbose:
            print(name, out[name])
    return out


if __name__ == "__main__":
    run()
