"""
The Causal Digital Twin: a learned Structural Causal Model.

For every variable we learn a structural equation that uses ONLY its
discovered causal parents (never mere correlates):

    X_t = f_X( pa(X)_{t-lag} ) + U_X          (additive spline model, Ridge)
    P(failure_t) = sigmoid( g( pa(failure) ) ) (additive spline logistic)

Spline features with *linear extrapolation* keep the model smooth and
physically sensible when an intervention pushes a variable outside the
range seen in history.

What the twin can do
  * simulate(): Monte-Carlo roll-outs of the plant under any intervention
      - shift  : X := f_X(...) * (1 + delta)     ("reduce X by 7%")
      - set    : X := value                      (hard do-intervention)
    with common random numbers across scenarios (paired comparisons) and a
    bootstrap ensemble of mechanisms (epistemic uncertainty).
  * counterfactual(): Pearl's abduction-action-prediction on an observed
    history: recover each step's noise U from the data, change one cause,
    replay. Answers "would THIS failure have happened if ...?".
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline, make_union
from sklearn.preprocessing import PolynomialFeatures, SplineTransformer, StandardScaler

from .discovery import CausalGraph


def _feature_pipe(interactions: bool = True):
    """Additive splines per parent (nonlinear main effects, linear
    extrapolation) + pairwise products (interactions such as
    load ~ speed x feed x hardness)."""
    if not interactions:
        return SplineTransformer(n_knots=5, degree=3, knots="quantile",
                                 extrapolation="linear", include_bias=False)
    return make_union(
        SplineTransformer(n_knots=8, degree=3, knots="quantile",
                          extrapolation="linear", include_bias=False),
        make_pipeline(StandardScaler(), PolynomialFeatures(2, interaction_only=True,
                                                           include_bias=False)))


@dataclass
class Mechanism:
    var: str
    inputs: list            # [(parent, lag)]
    model: object
    binary: bool
    resid: np.ndarray | None = None
    lo: float = -np.inf
    hi: float = np.inf

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.binary:
            return self.model.predict_proba(X)[:, 1]
        return np.clip(self.model.predict(X), self.lo, self.hi)


@dataclass
class CausalTwin:
    graph: CausalGraph
    target: str = "failure"
    tau_max: int = 2
    n_members: int = 5
    seed: int = 0
    interactions: bool = True   # False = additive splines only (large systems)
    members: list = field(default_factory=list)
    variables: list = field(default_factory=list)
    stats: dict = field(default_factory=dict)

    # --------------------------------------------------------------- fit
    def inputs_for(self, var: str) -> list[tuple[str, int]]:
        tests = self.graph.tests
        sig = tests[(tests["effect"] == var) & tests["significant"]]
        inputs = [(c, int(l)) for c, l in zip(sig["cause"], sig["lag"])
                  if l <= self.tau_max]
        if var != self.target and (var, 1) not in inputs:
            inputs.append((var, 1))  # inertia / autoregression
        return sorted(set(inputs), key=lambda x: (x[0] != var, x[0], x[1]))

    def fit(self, df: pd.DataFrame) -> "CausalTwin":
        seg = df["_segment"].values if "_segment" in df.columns else None
        df = df.drop(columns="_segment") if seg is not None else df
        self.variables = list(df.columns)
        self.df_fit = df
        X = df.values.astype(float)
        self.idx = {v: i for i, v in enumerate(self.variables)}
        rng = np.random.default_rng(self.seed)
        n = len(df)
        valid = np.arange(self.tau_max, n)
        if seg is not None:  # skip rows whose lags cross into another recording
            valid = valid[seg[valid] == seg[valid - self.tau_max]]
        for m in range(self.n_members):
            if m == 0:
                rows = valid
            else:  # moving-block bootstrap for the ensemble
                block = 250
                starts = rng.integers(self.tau_max, n - block, size=(n // block))
                rows = np.concatenate([np.arange(s, s + block) for s in starts])
                rows = np.intersect1d(rows, valid) if seg is not None else rows
            self.members.append(self._fit_member(X, rows))
        for v in self.variables:
            x = df[v].values
            self.stats[v] = {"mean": float(x.mean()), "std": float(x.std()),
                             "median": float(np.median(x)), "min": float(x.min()),
                             "max": float(x.max())}
        return self

    def _design(self, hist_getter, inputs):
        return np.column_stack([hist_getter(p, l) for p, l in inputs])

    def _fit_member(self, X, rows) -> dict:
        mech = {}
        for v in self.variables:
            inputs = self.inputs_for(v)
            binary = set(np.unique(X[:, self.idx[v]])) <= {0.0, 1.0}
            y = X[rows, self.idx[v]]
            if not inputs:
                inputs = [(v, 1)]
            D = np.column_stack([X[rows - l, self.idx[p]] for p, l in inputs])
            if binary:
                model = make_pipeline(_feature_pipe(self.interactions), StandardScaler(),
                                      LogisticRegression(C=5.0, max_iter=3000))
                model.fit(D, y)
                mech[v] = Mechanism(v, inputs, model, True)
            else:
                model = make_pipeline(_feature_pipe(self.interactions),
                                      Ridge(alpha=1e-3 if self.interactions else 1.0))
                model.fit(D, y)
                resid = y - model.predict(D)
                span = y.max() - y.min()
                mech[v] = Mechanism(v, inputs, model, False, resid,
                                    y.min() - 0.5 * span, y.max() + 0.5 * span)
        return mech

    # ---------------------------------------------------------- hazards
    def hazard_series(self, df: pd.DataFrame) -> np.ndarray:
        """One-step-ahead failure probability for every row of `df`."""
        mech = self.members[0][self.target]
        X = df[self.variables].values
        out = np.full(len(df), np.nan)
        rows = np.arange(self.tau_max, len(df))
        D = np.column_stack([X[rows - l, self.idx[p]] for p, l in mech.inputs])
        out[rows] = mech.predict(D)
        return out

    # --------------------------------------------------------- simulate
    def simulate(self, history: np.ndarray, scenarios: list[dict], horizon: int = 20,
                 n_samples: int = 64, seed: int = 1, return_paths: bool = False,
                 metric: str = "mean_hazard"):
        """
        history   : array [n_starts, tau_max, n_vars]  (oldest first)
        scenarios : list of {var: ("shift", delta) | ("set", value)}
        Returns risk array [n_scenarios, n_starts, n_samples]. metric:
          "mean_hazard": average per-cycle failure probability over the horizon
          "window"     : P(at least one failure within `horizon` steps)
        Common random numbers
        are shared across scenarios, so differences are paired.
        """
        rng = np.random.default_rng(seed)
        n_st, tm, d = history.shape
        S, K = len(scenarios), self.n_members
        R = S * n_st * n_samples
        buf = np.repeat(history[None, :, None], S, axis=0)
        buf = np.repeat(buf, n_samples, axis=2).reshape(R, tm, d).copy()
        member = np.tile(np.arange(n_samples) % K, S * n_st)
        # common random numbers: residual draws depend on (start, sample, step)
        u = rng.random((horizon, n_st * n_samples, d))
        u = np.tile(u, (1, S, 1))
        surv = np.ones(R)
        haz_sum = np.zeros(R)
        paths = [] if return_paths else None
        scen_id = np.repeat(np.arange(S), n_st * n_samples)
        # natural (pre-intervention) history: shift interventions are offsets
        # from the natural trajectory and must not compound via own lags
        nat = buf.copy()
        for h in range(horizon):
            new = np.empty((R, d))
            new_nat = np.empty((R, d))
            for v in self.variables:
                j = self.idx[v]
                col = np.empty(R)
                for k in range(K):
                    mk = member == k
                    mech = self.members[k][v]
                    D = np.column_stack([(nat if p == v else buf)[mk, tm - l, self.idx[p]]
                                         for p, l in mech.inputs])
                    pred = mech.predict(D)
                    if not mech.binary:
                        res = mech.resid
                        pred = pred + res[(u[h, mk, j] * len(res)).astype(int)]
                    col[mk] = pred
                if v == self.target:
                    p = col
                    surv *= 1.0 - p
                    haz_sum += p
                    col = (u[h, :, j] < p).astype(float)
                    new_nat[:, j] = col
                else:
                    new_nat[:, j] = col
                    for s, sc in enumerate(scenarios):
                        if v in sc:
                            kind, val = sc[v]
                            ms = scen_id == s
                            col[ms] = col[ms] * (1.0 + val) if kind == "shift" else val
                new[:, j] = col
            buf = np.concatenate([buf[:, 1:], new[:, None]], axis=1)
            nat = np.concatenate([nat[:, 1:], new_nat[:, None]], axis=1)
            if return_paths:
                paths.append(new.reshape(S, n_st, n_samples, d))
        risk = (haz_sum / horizon) if metric == "mean_hazard" else (1.0 - surv)
        risk = risk.reshape(S, n_st, n_samples)
        if return_paths:
            return risk, np.stack(paths, axis=3)  # [S, starts, samples, H, d]
        return risk

    def history_at(self, df: pd.DataFrame, t_list) -> np.ndarray:
        X = df[self.variables].values
        return np.stack([X[t - self.tau_max + 1: t + 1] for t in t_list])

    # --------------------------------------------------- counterfactual
    def counterfactual(self, df: pd.DataFrame, t_fail: int, intervention: dict,
                       window: int = 30) -> dict:
        """Abduction-action-prediction over [t_fail-window, t_fail].
        Returns factual vs counterfactual hazard at the failure step and the
        cumulative risk over the window."""
        mechs = self.members[0]
        X = df[self.variables].values.astype(float)
        t0 = t_fail - window
        # abduction: noise terms that reproduce the observed history exactly
        U = {}
        for v in self.variables:
            m = mechs[v]
            if m.binary:
                continue
            rows = np.arange(t0, t_fail + 1)
            D = np.column_stack([X[rows - l, self.idx[p]] for p, l in m.inputs])
            U[v] = X[rows, self.idx[v]] - m.predict(D)
        Xc = X.copy()
        haz_f, haz_c = [], []
        for i, t in enumerate(range(t0, t_fail + 1)):
            for v in self.variables:
                m = mechs[v]
                Dc = np.array([[Xc[t - l, self.idx[p]] for p, l in m.inputs]])
                if m.binary:
                    Df = np.array([[X[t - l, self.idx[p]] for p, l in m.inputs]])
                    haz_f.append(float(m.predict(Df)[0]))
                    haz_c.append(float(m.predict(Dc)[0]))
                    continue
                val = m.predict(Dc)[0] + U[v][i]
                if v in intervention:
                    kind, a = intervention[v]
                    val = val * (1 + a) if kind == "shift" else a
                Xc[t, self.idx[v]] = val
        haz_f, haz_c = np.array(haz_f), np.array(haz_c)
        return {"hazard_factual": haz_f, "hazard_cf": haz_c,
                "p_fail_factual": float(haz_f[-1]), "p_fail_cf": float(haz_c[-1]),
                "window_risk_factual": float(1 - np.prod(1 - haz_f[-10:])),
                "window_risk_cf": float(1 - np.prod(1 - haz_c[-10:])),
                "cf_path": pd.DataFrame(Xc[t0:t_fail + 1], columns=self.variables),
                "factual_path": pd.DataFrame(X[t0:t_fail + 1], columns=self.variables)}
