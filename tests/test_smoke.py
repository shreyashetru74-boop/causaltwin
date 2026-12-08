"""Fast end-to-end checks (~20 s):  python -m pytest -q"""
import numpy as np

from causaltwin.discovery import discover, graph_metrics
from causaltwin.ingest import align_streams
from causaltwin.recommend import recommend
from causaltwin.simulator import ACTIONABLE, VARIABLES, PlantParams, PlantSimulator, true_graph
from causaltwin.twin import CausalTwin


def _data(n=8000):
    sim = PlantSimulator(params=PlantParams(regime_change_at=None), seed=3)
    truth, sensors, events = sim.simulate(n)
    df, _ = align_streams(sensors, events)
    return sim, truth, df[VARIABLES].reset_index(drop=True)


def test_ingestion_aligns_with_truth():
    _, truth, df = _data(3000)
    assert len(df) == len(truth)
    assert (df["motor_load"] - truth["motor_load"]).abs().mean() < 0.1


def test_discovery_beats_correlation_and_ignores_spurious_fan():
    _, _, df = _data()
    g = discover(df.iloc[2000:])
    m = graph_metrics(g.edge_set(), true_graph(1))
    assert m["f1"] > 0.8
    assert "failure" not in [b for (a, b) in g.edge_set() if a == "cabinet_fan"]
    assert "cabinet_fan" not in g.ancestors("failure")


def test_twin_effects_match_ground_truth():
    sim, truth, df = _data()
    w = df.iloc[2000:].reset_index(drop=True)
    tw = CausalTwin(discover(w), n_members=2).fit(w)
    haz = tw.hazard_series(w)
    starts = np.where(haz > np.nanquantile(haz, 0.9))[0][:15]
    scen = [{}, {"feed_rate": ("shift", -0.1)}, {"cabinet_fan": ("shift", 0.1)}]
    r = tw.simulate(tw.history_at(w, starts), scen, n_samples=20)
    pred = 1 - r[1:].mean(axis=(1, 2)) / r[0].mean()
    t = sim.true_intervention_risk(truth, list(starts + 2000),
                                   [{}, {"feed_rate": -0.1}, {"cabinet_fan": 0.1}], n_worlds=100)
    true = 1 - t[:, 1:].mean(0) / t[:, 0].mean()
    assert pred[0] > 0.15 and true[0] > 0.15          # feed reduction really helps
    assert abs(pred[1]) < 0.02 and abs(true[1]) < 0.02  # fan is a red herring


def test_recommendation_meets_target():
    _, _, df = _data()
    w = df.iloc[2000:].reset_index(drop=True)
    tw = CausalTwin(discover(w), n_members=2).fit(w)
    haz = tw.hazard_series(w)
    starts = np.where(haz > np.nanquantile(haz, 0.9))[0][:15]
    rec = recommend(tw, tw.history_at(w, starts), ACTIONABLE, target=0.3, n_samples=16)
    assert rec["plans"] and rec["plans"][0].reduction >= 0.28
    assert "cabinet_fan" not in rec["plans"][0].actions
