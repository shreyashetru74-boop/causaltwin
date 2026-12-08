"""
Time-lagged causal discovery (PCMCI-style) with nonlinear conditional
independence tests.

Step 1 (PC1)  For every variable, find a small set of lagged candidate
              parents by iteratively removing candidates that become
              independent once stronger parents are conditioned on.
Step 2 (MCI)  Momentary Conditional Independence: test X_{t-tau} -> Y_t
              conditioning on the parents of Y *and* the parents of X.
              Conditioning on the parents of X removes autocorrelation and
              common-driver effects, which is what separates
              "correlated with failure" from "causes failure".
CI test       Partial correlation after *nonlinear* residualisation (spline
              basis of each conditioning variable) + Fisher-z, with
              Benjamini-Hochberg FDR control and an effect-size floor.

Because effects only travel forward in time, every discovered lagged edge is
automatically oriented.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats
from joblib import Parallel, delayed
from sklearn.preprocessing import SplineTransformer


@dataclass
class DiscoveryConfig:
    tau_max: int = 2
    alpha_pc: float = 0.05
    alpha_mci: float = 0.01
    r_min: float = 0.05           # effect-size floor (partial correlation)
    # edges into a rare binary target have attenuated partial correlations
    target: str = "failure"
    r_min_target: float = 0.03
    alpha_target: float = 0.05
    max_cond_pc: int = 6
    max_conds_py: int = 12
    max_conds_px: int = 3
    n_knots: int = 5
    # background knowledge: variables nothing in the system can cause
    exogenous: tuple = ("ambient_temp", "material_hardness")
    # parallel workers over target variables (threads; numpy releases the GIL)
    n_jobs: int = -1


@dataclass
class CausalGraph:
    variables: list[str]
    # (cause, effect) -> dict(lag, r, p, q, confidence)
    edges: dict = field(default_factory=dict)
    lag_parents: dict = field(default_factory=dict)   # var -> [(parent, lag)]
    tests: pd.DataFrame | None = None

    def edge_set(self, exclude_self: bool = True) -> set[tuple[str, str]]:
        return {e for e in self.edges if not (exclude_self and e[0] == e[1])}

    def parents(self, var: str) -> list[str]:
        return [a for (a, b) in self.edges if b == var and a != var]

    def children(self, var: str) -> list[str]:
        return [b for (a, b) in self.edges if a == var and b != var]

    def ancestors(self, var: str) -> set[str]:
        seen, stack = set(), [var]
        while stack:
            v = stack.pop()
            for p in self.parents(v):
                if p not in seen:
                    seen.add(p)
                    stack.append(p)
        return seen

    def paths(self, src: str, dst: str, max_len: int = 6) -> list[list[str]]:
        out = []

        def dfs(node, path):
            if len(path) > max_len:
                return
            if node == dst:
                out.append(path)
                return
            for c in self.children(node):
                if c not in path:
                    dfs(c, path + [c])
        dfs(src, [src])
        return out

    def to_frame(self) -> pd.DataFrame:
        rows = [{"cause": a, "effect": b, **v} for (a, b), v in self.edges.items() if a != b]
        return pd.DataFrame(rows).sort_values("r", key=np.abs, ascending=False) \
            if rows else pd.DataFrame(columns=["cause", "effect", "lag", "r", "p", "q"])


class LaggedData:
    """Pre-computes every (variable, lag) column and its spline basis."""

    def __init__(self, df: pd.DataFrame, max_lag: int, n_knots: int = 5):
        seg = None
        if "_segment" in df.columns:  # several independent recordings stacked
            seg = df["_segment"].values
            df = df.drop(columns="_segment")
        self.vars = list(df.columns)
        X = df.values.astype(float)
        self.N = len(X) - max_lag
        keep = np.ones(self.N, dtype=bool) if seg is None else (seg[max_lag:] == seg[:len(seg) - max_lag])
        self.max_lag = max_lag
        self.col = {}
        self.basis = {}
        for i, v in enumerate(self.vars):
            for tau in range(max_lag + 1):
                x = X[max_lag - tau: len(X) - tau, i][keep]
                x = (x - x.mean()) / (x.std() + 1e-12)
                self.col[(v, tau)] = x
                if len(np.unique(x[:2000])) <= 5:
                    b = x[:, None]
                else:
                    b = SplineTransformer(n_knots=n_knots, degree=2, knots="quantile",
                                          include_bias=False).fit_transform(x[:, None])
                    b = b - b.mean(axis=0)
                self.basis[(v, tau)] = b
        self.N = int(keep.sum())

    def ci_test(self, x_key, y_key, z_keys) -> tuple[float, float]:
        x, y = self.col[x_key], self.col[y_key]
        if z_keys:
            D = np.hstack([np.ones((self.N, 1))] + [self.basis[k] for k in z_keys])
            coef, *_ = np.linalg.lstsq(D, np.column_stack([x, y]), rcond=None)
            res = np.column_stack([x, y]) - D @ coef
            rx, ry = res[:, 0], res[:, 1]
            k = D.shape[1]
        else:
            rx, ry, k = x - x.mean(), y - y.mean(), 1
        r = float(np.dot(rx, ry) / (np.linalg.norm(rx) * np.linalg.norm(ry) + 1e-12))
        r = max(min(r, 0.999999), -0.999999)
        zstat = np.arctanh(r) * np.sqrt(max(self.N - k - 3, 1))
        p = float(2 * stats.norm.sf(abs(zstat)))
        return r, p


def discover(df: pd.DataFrame, cfg: DiscoveryConfig | None = None) -> CausalGraph:
    cfg = cfg or DiscoveryConfig()
    tm = cfg.tau_max
    data = LaggedData(df, 2 * tm, cfg.n_knots)
    V = data.vars
    candidates = [(v, tau) for v in V for tau in range(1, tm + 1)]

    # ------------------------------------------------------------- PC1
    def pc1(target):
        y = (target, 0)
        parents = list(candidates)
        strength = {c: np.inf for c in parents}
        for p in range(cfg.max_cond_pc + 1):
            if len(parents) - 1 < p:
                break
            kept = []
            for c in parents:
                others = [o for o in parents if o != c][:p]
                r, pv = data.ci_test(c, y, others)
                strength[c] = min(strength[c], abs(r))
                if pv <= cfg.alpha_pc and abs(r) >= cfg.r_min / 2:
                    kept.append(c)
            parents = sorted(kept, key=lambda c: -strength[c])
        return parents

    par = Parallel(n_jobs=cfg.n_jobs, prefer="threads")
    lag_parents = dict(zip(V, par(delayed(pc1)(t) for t in V)))

    # ------------------------------------------------------------- MCI
    def mci(target):
        y = (target, 0)
        out = []
        for c in candidates:
            src, tau = c
            zy = [q for q in lag_parents[target] if q != c][:cfg.max_conds_py]
            # parents of the cause (excluding its own past, which would strip
            # the persistent signal of slow drivers such as material hardness)
            zx = [(v, l + tau) for (v, l) in lag_parents[src]
                  if l + tau <= 2 * tm and v != src][:cfg.max_conds_px]
            z = list(dict.fromkeys(zy + [k for k in zx if k != c]))
            r, pv = data.ci_test(c, y, z)
            out.append({"cause": src, "lag": tau, "effect": target, "r": r, "p": pv})
        return out

    rows = [r for chunk in par(delayed(mci)(t) for t in V) for r in chunk]
    tests = pd.DataFrame(rows)
    # Benjamini-Hochberg over non-self tests
    mask = tests["cause"] != tests["effect"]
    q = np.ones(len(tests))
    pv = tests.loc[mask, "p"].values
    order = np.argsort(pv)
    m = len(pv)
    adj = pv[order] * m / (np.arange(m) + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    qq = np.empty(m)
    qq[order] = np.minimum(adj, 1.0)
    q[mask.values] = qq
    q[~mask.values] = tests.loc[~mask, "p"].values
    tests["q"] = q
    floor = np.where(tests["effect"] == cfg.target, cfg.r_min_target, cfg.r_min)
    alpha = np.where(tests["effect"] == cfg.target, cfg.alpha_target, cfg.alpha_mci)
    tests["significant"] = (tests["q"] < alpha) & (tests["r"].abs() >= floor)
    forbidden = tests["effect"].isin(cfg.exogenous) & (tests["cause"] != tests["effect"])
    tests.loc[forbidden, "significant"] = False

    g = CausalGraph(variables=V, lag_parents=lag_parents, tests=tests)
    sig = tests[tests["significant"]]
    for (a, b), grp in sig.groupby(["cause", "effect"]):
        best = grp.loc[grp["r"].abs().idxmax()]
        g.edges[(a, b)] = {"lag": int(best["lag"]), "r": float(best["r"]),
                           "p": float(best["p"]), "q": float(best["q"]), "confidence": 1.0}
    return g


def bootstrap_confidence(df: pd.DataFrame, graph: CausalGraph, cfg: DiscoveryConfig | None = None,
                         n_boot: int = 8, frac: float = 0.7, seed: int = 0) -> CausalGraph:
    """Edge stability: re-run discovery on random contiguous sub-windows and
    record how often each edge re-appears. Also adds 'unstable' edges that
    show up in >=50% of resamples but not in the full run."""
    rng = np.random.default_rng(seed)
    n = len(df)
    L = int(n * frac)
    counts: dict = {}
    for _ in range(n_boot):
        s = int(rng.integers(0, n - L + 1))
        gb = discover(df.iloc[s:s + L], cfg)
        for e in gb.edge_set():
            counts[e] = counts.get(e, 0) + 1
    for e, v in graph.edges.items():
        v["confidence"] = counts.get(e, 0) / n_boot if e[0] != e[1] else 1.0
    graph.bootstrap_counts = {e: c / n_boot for e, c in counts.items()}
    return graph


def correlation_graph(df: pd.DataFrame, threshold: float = 0.15, lag: int = 1) -> set:
    """Baseline: what a purely correlational analysis would call 'causes'."""
    X = df.values
    V = list(df.columns)
    a, b = X[:-lag], X[lag:]
    edges = set()
    for i, u in enumerate(V):
        for j, w in enumerate(V):
            if i == j:
                continue
            r = np.corrcoef(a[:, i], b[:, j])[0, 1]
            if abs(r) >= threshold:
                edges.add((u, w))
    return edges


def graph_metrics(found: set, truth: set) -> dict:
    tp = len(found & truth)
    fp = len(found - truth)
    fn = len(truth - found)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": round(prec, 3),
            "recall": round(rec, 3), "f1": round(f1, 3), "shd": fp + fn}


def stability_select(df: pd.DataFrame, cfg: DiscoveryConfig | None = None, n_boot: int = 10,
                     frac: float = 0.7, threshold: float = 0.5, seed: int = 0) -> CausalGraph:
    """Stability selection (Meinshausen & Buehlmann, 2010) for the causal graph:
    keep an edge only if it is found in >= `threshold` of the votes (full run
    + `n_boot` random contiguous sub-windows). Removes fragile false edges and
    recovers weak true edges that the single full-sample run narrowly missed.
    Each kept edge's `confidence` is its vote share."""
    g = discover(df, cfg)
    g = bootstrap_confidence(df, g, cfg, n_boot=n_boot, frac=frac, seed=seed)
    votes = {e: c * n_boot for e, c in g.bootstrap_counts.items()}
    for e in g.edge_set():
        votes[e] = votes.get(e, 0) + 1
    keep = {e for e, v in votes.items() if v / (n_boot + 1) >= threshold}
    tests = g.tests
    selfmask = tests["cause"] == tests["effect"]
    new_sig = tests["significant"] & selfmask
    edges = {}
    for (a, b) in keep:
        rows = tests[(tests["cause"] == a) & (tests["effect"] == b)]
        sig_rows = rows[rows["significant"]]
        use = sig_rows if len(sig_rows) else rows.loc[[rows["r"].abs().idxmax()]]
        new_sig.loc[use.index] = True
        best = use.loc[use["r"].abs().idxmax()]
        edges[(a, b)] = {"lag": int(best["lag"]), "r": float(best["r"]), "p": float(best["p"]),
                         "q": float(best["q"]), "confidence": round(votes[(a, b)] / (n_boot + 1), 3)}
    tests = tests.copy()
    tests["significant"] = new_sig
    out = CausalGraph(variables=g.variables, edges=edges, lag_parents=g.lag_parents, tests=tests)
    out.bootstrap_counts = {e: v / (n_boot + 1) for e, v in votes.items()}
    out.dropped_unstable = sorted(g.edge_set() - keep)
    out.recovered_stable = sorted(keep - g.edge_set())
    return out
