"""
Tennessee Eastman Process benchmark: fault detection + ROOT-CAUSE
localisation on the standard industrial benchmark (52 variables, 3-min
sampling, closed-loop control, faults introduced at sample 160).

Protocol
  1. Learn the causal twin (52 structural equations) from normal operation
     only: d00.dat plus the pre-fault part (first 160 samples) of each test
     run, stacked as independent recordings.
  2. Stream each faulty test run through the twin. A CUSUM on every
     equation's one-step residual says WHEN the plant stopped obeying its
     learned physics and WHICH equation broke first -> root-cause candidate.
  3. Compare the ranking with the physically documented fault location, and
     against the classic data-driven baseline (PCA SPE contribution plot).
  4. False alarms: stream the fault-free test run d00_te.dat.

Root-cause sets come from the published fault descriptions (Downs & Vogel
1993): e.g. IDV(4) reactor cooling-water inlet temperature acts on the
reactor temperature / cooling loop (XMEAS 9, XMEAS 21, XMV 10).
"""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from ..discovery import DiscoveryConfig, discover
from ..dynamic import one_step_residuals
from ..twin import CausalTwin
from .fetch import ROOT

NAMES = ([f"XMEAS{i}" for i in range(1, 42)] + [f"XMV{i}" for i in range(1, 12)])
DESC = {
    "XMEAS1": "A feed (stream 1)", "XMEAS2": "D feed", "XMEAS3": "E feed", "XMEAS4": "A+C feed (stream 4)",
    "XMEAS5": "recycle flow", "XMEAS6": "reactor feed rate", "XMEAS7": "reactor pressure",
    "XMEAS8": "reactor level", "XMEAS9": "reactor temperature", "XMEAS10": "purge rate",
    "XMEAS11": "separator temperature", "XMEAS12": "separator level", "XMEAS13": "separator pressure",
    "XMEAS14": "separator underflow", "XMEAS15": "stripper level", "XMEAS16": "stripper pressure",
    "XMEAS17": "stripper underflow", "XMEAS18": "stripper temperature", "XMEAS19": "stripper steam flow",
    "XMEAS20": "compressor work", "XMEAS21": "reactor cooling-water outlet temp",
    "XMEAS22": "condenser cooling-water outlet temp",
    "XMV1": "D feed valve", "XMV2": "E feed valve", "XMV3": "A feed valve", "XMV4": "A+C feed valve",
    "XMV5": "compressor recycle valve", "XMV6": "purge valve", "XMV7": "separator liquid valve",
    "XMV8": "stripper liquid valve", "XMV9": "stripper steam valve", "XMV10": "reactor cooling-water valve",
    "XMV11": "condenser cooling-water valve",
}
FAULTS = {
    1: ("A/C feed ratio step (stream 4)", {"XMEAS4", "XMV4"}),
    4: ("reactor cooling-water inlet temp step", {"XMEAS9", "XMEAS21", "XMV10"}),
    5: ("condenser cooling-water inlet temp step", {"XMEAS22", "XMV11"}),
    6: ("A feed loss (stream 1)", {"XMEAS1", "XMV3"}),
    7: ("C header pressure loss (stream 4)", {"XMEAS4", "XMV4"}),
    11: ("reactor cooling-water inlet temp random variation", {"XMEAS9", "XMEAS21", "XMV10"}),
    12: ("condenser cooling-water inlet temp random variation", {"XMEAS22", "XMV11"}),
    14: ("reactor cooling-water valve sticking", {"XMEAS9", "XMEAS21", "XMV10"}),
    15: ("condenser cooling-water valve sticking", {"XMEAS22", "XMV11"}),
}
FAULT_AT = 160
MINUTES_PER_SAMPLE = 3


def load(name: str) -> pd.DataFrame:
    a = np.loadtxt(os.path.join(ROOT, "tep", name))
    if a.shape[0] == 52:      # d00.dat is stored transposed
        a = a.T
    return pd.DataFrame(a, columns=NAMES)


def localise(z: pd.DataFrame, graph, start: int, window: int = 60, thr: float = 4.0) -> list[str]:
    """Causal root-cause ranking.
    1. Anomaly of each structural equation = mean squared standardised
       residual after the fault (a downstream variable whose PARENTS moved is
       still explained by its equation, so its residual stays small).
    2. Descendant adjustment: among anomalous equations, those with no
       anomalous causal ancestor are root-cause candidates and rank first."""
    sc = (z.loc[start:start + window] ** 2).mean()
    anom = set(sc[sc > thr].index)
    roots = [v for v in anom if not (graph.ancestors(v) & (anom - {v}))]
    rest = [v for v in sc.sort_values(ascending=False).index if v not in roots]
    return sorted(roots, key=lambda v: -sc[v]) + rest


def detect(stat: np.ndarray, thr: float, consecutive: int = 3):
    above = stat > thr
    return next((i for i in range(len(above) - consecutive + 1) if above[i:i + consecutive].all()), None)


def run(verbose=True, window: int = 60) -> dict:
    t0 = time.time()
    norm = load("d00.dat")
    tests = {f: load(f"d{f:02d}_te.dat") for f in FAULTS}
    normal_te = load("d00_te.dat")
    cal_part, fa_part = normal_te.iloc[:480], normal_te.iloc[480:].reset_index(drop=True)
    # normal training data: d00 + pre-fault part of every test run
    segs = [norm.assign(_segment=0)]
    for i, d in enumerate(tests.values()):
        segs.append(d.iloc[:FAULT_AT].assign(_segment=i + 1))
    train = pd.concat(segs, ignore_index=True)
    trainX = train.drop(columns="_segment")
    cfg = DiscoveryConfig(tau_max=1, exogenous=(), target="__none__", max_cond_pc=4, max_conds_py=8)
    g = discover(train, cfg)
    twin = CausalTwin(g, target="__none__", tau_max=1, n_members=1, interactions=False).fit(train)
    t_fit = time.time() - t0

    # held-out calibration (first half of the fault-free test run)
    cal = one_step_residuals(twin, cal_part)
    mu, sd = cal.mean(), cal.std() + 1e-9

    def zres(d):
        return (one_step_residuals(twin, d) - mu) / sd
    def t2(z):  # robust: one wild equation cannot dominate the plant-wide statistic
        return (z.clip(-3, 3) ** 2).mean(axis=1)
    t2_cal = t2(zres(cal_part)).values
    t2_thr = float(np.quantile(t2_cal, 0.99))

    # PCA baseline with the same data, calibration and rules
    m_, s_ = trainX.mean(), trainX.std() + 1e-9
    pca = PCA(n_components=0.9).fit(((trainX - m_) / s_).values)

    def pres(d):
        X = ((d - m_) / s_).values
        return X - pca.inverse_transform(pca.transform(X))
    spe_thr = float(np.quantile((pres(cal_part) ** 2).sum(1), 0.99))

    out = {"n_variables": 52, "n_edges": len(g.edge_set()), "fit_seconds": round(t_fit, 1),
           "train_rows": len(train), "faults": {}}
    # false-alarm rate on unseen fault-free data
    out["twin_false_alarm_rate"] = float((t2(zres(fa_part)) > t2_thr).mean())
    out["pca_false_alarm_rate"] = float(((pres(fa_part) ** 2).sum(1) > spe_thr).mean())

    for f, (desc, truth) in FAULTS.items():
        d = tests[f]
        z = zres(d)
        post = t2(z).loc[FAULT_AT:].values
        det = detect(post, t2_thr)
        rank = localise(z, g, FAULT_AT, window)
        R = pres(d)
        spe = (R ** 2).sum(1)
        pdet = detect(spe[FAULT_AT:], spe_thr)
        contrib = (R[FAULT_AT:FAULT_AT + window + 1] ** 2).mean(0)
        prank = [NAMES[i] for i in np.argsort(-contrib)]

        def hit(r, n):
            return bool(set(r[:n]) & truth)
        res = {"description": desc, "truth": sorted(truth),
               "twin_detect_delay_min": None if det is None else det * MINUTES_PER_SAMPLE,
               "twin_detection_rate": float((post > t2_thr).mean()),
               "twin_top3": rank[:3], "twin_hit1": hit(rank, 1), "twin_hit3": hit(rank, 3),
               "pca_detect_delay_min": None if pdet is None else pdet * MINUTES_PER_SAMPLE,
               "pca_detection_rate": float((spe[FAULT_AT:] > spe_thr).mean()),
               "pca_top3": prank[:3], "pca_hit1": hit(prank, 1), "pca_hit3": hit(prank, 3)}
        out["faults"][f] = res
        if verbose:
            print(f"IDV{f:>2} {desc[:44]:44s} | twin: det {res['twin_detect_delay_min']} min, "
                  f"rate {res['twin_detection_rate']:.2f}, top3 {res['twin_top3']} "
                  f"| PCA: det {res['pca_detect_delay_min']} min, rate {res['pca_detection_rate']:.2f}, "
                  f"top3 {res['pca_top3']}")
    F = list(out["faults"].values())
    out["summary"] = {
        "faults": len(F),
        "twin_root_cause_top1": sum(r["twin_hit1"] for r in F), "twin_root_cause_top3": sum(r["twin_hit3"] for r in F),
        "pca_root_cause_top1": sum(r["pca_hit1"] for r in F), "pca_root_cause_top3": sum(r["pca_hit3"] for r in F),
        "twin_mean_detection_rate": float(np.mean([r["twin_detection_rate"] for r in F])),
        "pca_mean_detection_rate": float(np.mean([r["pca_detection_rate"] for r in F])),
        "twin_false_alarm_rate": out["twin_false_alarm_rate"], "pca_false_alarm_rate": out["pca_false_alarm_rate"],
        "runtime_s": round(time.time() - t0, 1),
    }
    if verbose:
        print("summary", out["summary"])
    return out


if __name__ == "__main__":
    run()
