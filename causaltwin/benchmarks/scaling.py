"""
Scalability: causal discovery time and accuracy as the system grows.

Random nonlinear lagged structural causal models with d variables (each
variable: own inertia + 1-3 random causes, tanh/quadratic mechanisms),
4,000 time steps each.

    python -m causaltwin.benchmarks.scaling
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from ..discovery import DiscoveryConfig, discover, graph_metrics


def random_scm(d: int, n: int = 4000, seed: int = 0):
    rng = np.random.default_rng(seed)
    parents = {j: rng.choice([i for i in range(d) if i != j], size=rng.integers(1, 4), replace=False)
               for j in range(d)}
    coef = {(i, j): rng.choice([-1, 1]) * rng.uniform(0.4, 0.8) for j in parents for i in parents[j]}
    kind = {j: rng.choice(["lin", "tanh", "quad"]) for j in range(d)}
    X = np.zeros((n + 100, d))
    for t in range(1, n + 100):
        for j in range(d):
            s = sum(coef[(i, j)] * X[t - 1, i] for i in parents[j])
            f = {"lin": s, "tanh": 1.5 * np.tanh(s), "quad": s + 0.3 * s ** 2}[kind[j]]
            X[t, j] = 0.4 * X[t - 1, j] + 0.6 * np.clip(f, -5, 5) + rng.standard_normal()
    cols = [f"x{j}" for j in range(d)]
    truth = {(cols[i], cols[j]) for j in parents for i in parents[j]}
    return pd.DataFrame(X[100:], columns=cols), truth


def run(sizes=(10, 20, 40, 80, 160), verbose=True) -> list[dict]:
    out = []
    for d in sizes:
        df, truth = random_scm(d, seed=d)
        cfg = DiscoveryConfig(tau_max=1, exogenous=(), target="__none__", max_cond_pc=4, max_conds_py=8)
        t0 = time.time()
        g = discover(df, cfg)
        sec = time.time() - t0
        m = graph_metrics(g.edge_set(), truth)
        r = {"variables": d, "true_edges": len(truth), "seconds": round(sec, 1),
             "precision": m["precision"], "recall": m["recall"], "f1": m["f1"]}
        out.append(r)
        if verbose:
            print(r, flush=True)
    return out


if __name__ == "__main__":
    run()
