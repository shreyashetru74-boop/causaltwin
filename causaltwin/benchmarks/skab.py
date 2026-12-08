"""
SKAB benchmark: REAL sensor data from a physical water-circulation testbed
(pump, valves, tanks; 8 sensors at 1 Hz) with physically induced faults:
inlet/outlet valve closures, leaks, rotor imbalance, cavitation, hot water.

Protocol = the official SKAB leaderboard protocol: for each of the 34 runs,
learn from the first 400 seconds only, then score the rest.

Detection: a CausalTwin is learned from the 400 normal seconds (causal
graph + structural equations). The anomaly score is the mean squared
standardised residual of the structural equations ("the physics stopped
holding"), smoothed over 5 s. Alarm when it exceeds 1.5x its 99th
percentile on the training seconds.
Scoring: binary F1 / FAR / MAR over all test seconds (same definition as the
SKAB leaderboard). If you have cloned the SKAB repository yourself, set
SKAB_REPO=/path/to/SKAB to score with SKAB's own evaluation code instead.

Localisation: the same causal ranking as for the Tennessee Eastman
benchmark, compared with the physically expected sensors for each fault
type (our mapping, stated below), and with a non-causal baseline (largest
raw deviation from normal).
"""
from __future__ import annotations

import contextlib
import glob
import io
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

from ..discovery import DiscoveryConfig, discover
from ..dynamic import one_step_residuals
from ..twin import CausalTwin
from .fetch import ROOT
from .tep import localise

LEADERBOARD = {  # published SKAB outlier-detection leaderboard (F1, FAR %, MAR %)
    "Conv-AE": (0.78, 13.55, 28.02), "MSET": (0.78, 39.73, 14.13),
    "T-squared+Q (PCA)": (0.76, 26.62, 24.92), "LSTM-AE": (0.74, 29.96, 25.92),
    "T-squared": (0.66, 19.21, 42.6), "LSTM-VAE": (0.56, 9.13, 55.03),
    "Vanilla LSTM": (0.54, 12.54, 59.53), "Vanilla AE": (0.39, 2.59, 75.15),
    "Isolation forest": (0.29, 2.56, 82.89),
}
FLOW = {"Volume_Flow_RateRMS", "Pressure"}
EXPECTED = {  # physically expected first-affected sensors (our mapping)
    "valve1": FLOW, "valve2": FLOW,
    **{f"other/{i}.csv": FLOW for i in (1, 2, 3, 4)},                       # leaks / additions
    **{f"other/{i}.csv": {"Accelerometer1RMS", "Accelerometer2RMS"} for i in (5, 6, 7, 8, 9)},  # rotor imbalance
    "other/14.csv": {"Temperature", "Thermocouple"},                         # hot water supply
}


def _expected(key):
    return EXPECTED.get(key) or EXPECTED.get(key.split("/")[0])


def _official_metrics(skab_repo: str | None):
    """Use SKAB's own scoring code ONLY if the user points to a local clone of
    the SKAB repository (env SKAB_REPO or argument). Nothing is downloaded or
    executed automatically."""
    skab_repo = skab_repo or os.environ.get("SKAB_REPO")
    if not skab_repo or not os.path.exists(os.path.join(skab_repo, "core", "metrics.py")):
        return None
    sys.path.insert(0, skab_repo)
    try:
        from core.metrics import chp_score
        return chp_score
    except Exception:
        return None


def run(verbose=True, factor: float = 1.5, smooth: int = 5, skab_repo: str | None = None) -> dict:
    warnings.filterwarnings("ignore")
    t0 = time.time()
    files = sorted(f for f in glob.glob(os.path.join(ROOT, "skab", "*", "*.csv")) if "anomaly-free" not in f)
    cfg = DiscoveryConfig(tau_max=1, exogenous=(), target="__none__", r_min=0.1,
                          max_cond_pc=3, max_conds_py=6)
    pred_o, pred_cp, true_o, true_cp = [], [], [], []
    loc_twin, loc_raw = {}, {}
    for f in files:
        key = os.path.relpath(f, os.path.join(ROOT, "skab")).replace(os.sep, "/")
        df = pd.read_csv(f, sep=";", index_col="datetime", parse_dates=True)
        X = df.drop(columns=["anomaly", "changepoint"]).reset_index(drop=True)
        X.columns = [c.replace(" ", "_") for c in X.columns]
        tr = X.iloc[:400]
        g = discover(tr, cfg)
        tw = CausalTwin(g, target="__none__", tau_max=1, n_members=1, interactions=False).fit(tr)
        r = one_step_residuals(tw, tr)
        m, s = r.mean(), r.std() + 1e-9
        z = (one_step_residuals(tw, X) - m) / s
        score = (z ** 2).mean(axis=1).rolling(smooth, min_periods=1).mean()
        ref = score.loc[:399].quantile(0.99)
        score = score.reindex(range(len(X))).fillna(0)
        pred = pd.Series((score.values[400:] > factor * ref).astype(int), index=df.index[400:])
        cp = pred.diff().abs()
        cp.iloc[0] = pred.iloc[0]
        pred_o.append(pred)
        pred_cp.append(cp)
        true_o.append(df["anomaly"].iloc[400:])
        true_cp.append(df["changepoint"].iloc[400:])
        if _expected(key):
            onset = int(np.where(df["anomaly"].values > 0)[0][0])
            loc_twin[key] = localise(z, g, onset, window=60, thr=4.0)[:3]
            dev = (((X.iloc[onset:onset + 61] - tr.mean()) / (tr.std() + 1e-9)) ** 2).mean()
            loc_raw[key] = list(dev.sort_values(ascending=False).index[:3])

    out = {"runs": len(files)}
    chp = _official_metrics(skab_repo)
    if chp is not None:
        with contextlib.redirect_stdout(io.StringIO()):
            f1, far, mar = chp(true_o, pred_o, metric="binary")
            nab = chp(true_cp, pred_cp, metric="nab", window_width="60s",
                      anomaly_window_destination="righter")
        out["scoring"] = "official SKAB code"
        out["f1"], out["far"], out["mar"] = float(f1), float(far), float(mar)
        out["nab"] = {k: float(v) for k, v in nab.items()}
    else:
        y = pd.concat(true_o).values
        p = pd.concat(pred_o).values
        tp, fp = int(((p == 1) & (y == 1)).sum()), int(((p == 1) & (y == 0)).sum())
        fn, tn = int(((p == 0) & (y == 1)).sum()), int(((p == 0) & (y == 0)).sum())
        out["scoring"] = "local re-implementation"
        out["f1"] = round(2 * tp / (2 * tp + fp + fn), 3)
        out["far"], out["mar"] = round(100 * fp / (fp + tn), 2), round(100 * fn / (fn + tp), 2)

    def score(loc):
        ks = list(loc)
        return {"runs": len(ks), "top1": sum(loc[k][0] in _expected(k) for k in ks),
                "top3": sum(bool(set(loc[k][:3]) & _expected(k)) for k in ks)}
    out["localisation_twin"] = score(loc_twin)
    out["localisation_raw_deviation"] = score(loc_raw)
    out["localisation_detail"] = {k: {"twin": loc_twin[k], "raw": loc_raw[k], "expected": sorted(_expected(k))}
                                  for k in loc_twin}
    out["leaderboard"] = LEADERBOARD
    out["runtime_s"] = round(time.time() - t0, 1)
    if verbose:
        print({k: v for k, v in out.items() if k not in ("localisation_detail", "leaderboard")})
    return out


if __name__ == "__main__":
    run()
