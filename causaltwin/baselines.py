"""
What a conventional (non-causal) team would do - used to prove the point.

  * correlation_advice : pick the actionable variable most correlated with
                         upcoming failure and move it against the correlation.
  * predictive_whatif  : train a strong ML failure predictor (gradient
                         boosting) and do "what-if" by editing its input
                         features. This is the classic mistake: the model
                         learned associations, not mechanisms.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance


def future_failure(df: pd.DataFrame, target: str, horizon: int) -> pd.Series:
    f = df[target].values
    out = np.zeros(len(f))
    c = np.concatenate([[0], np.cumsum(f)])
    for i in range(len(f)):
        j = min(len(f), i + 1 + horizon)
        out[i] = 1.0 if c[j] - c[i + 1] > 0 else 0.0
    return pd.Series(out, index=df.index)


def correlations(df: pd.DataFrame, target: str, horizon: int) -> dict:
    y = future_failure(df, target, horizon)
    return {c: float(np.corrcoef(df[c], y)[0, 1]) for c in df.columns if c != target}


def correlation_advice(df, actionable, target, horizon) -> dict:
    corr = correlations(df, target, horizon)
    best = max(actionable, key=lambda v: abs(corr[v]))
    return {"lever": best, "direction": -int(np.sign(corr[best])), "corr": corr,
            "rationale": f"{best} has the strongest correlation with upcoming failure (r={corr[best]:+.2f})"}


class PredictiveBaseline:
    def __init__(self, target="failure", horizon=20, seed=0):
        self.target, self.horizon, self.seed = target, horizon, seed

    def fit(self, df: pd.DataFrame):
        self.features = [c for c in df.columns if c != self.target]
        y = future_failure(df, self.target, self.horizon)
        self.model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                                    random_state=self.seed)
        n = int(len(df) * 0.75)
        self.model.fit(df[self.features].iloc[:n], y.iloc[:n])
        from sklearn.metrics import roc_auc_score
        p = self.model.predict_proba(df[self.features].iloc[n:])[:, 1]
        self.auc = float(roc_auc_score(y.iloc[n:], p)) if y.iloc[n:].nunique() > 1 else float("nan")
        imp = permutation_importance(self.model, df[self.features].iloc[n:], y.iloc[n:],
                                     n_repeats=3, random_state=self.seed, scoring="roc_auc")
        self.importance = dict(zip(self.features, imp.importances_mean))
        return self

    def whatif(self, states: pd.DataFrame, var: str, delta: float) -> float:
        base = self.model.predict_proba(states[self.features])[:, 1].mean()
        s2 = states.copy()
        s2[var] = s2[var] * (1 + delta)
        new = self.model.predict_proba(s2[self.features])[:, 1].mean()
        return float(1 - new / max(base, 1e-9))

    def advice(self, states: pd.DataFrame, actionable, delta=0.10) -> dict:
        best, best_r, table = None, -np.inf, {}
        for v in actionable:
            for s in (-1, 1):
                r = self.whatif(states, v, s * delta)
                table[(v, s)] = r
                if r > best_r:
                    best, best_r = (v, s), r
        return {"lever": best[0], "direction": best[1], "predicted_reduction": best_r,
                "table": table}
