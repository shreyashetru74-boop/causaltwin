"""
CausalTwin - interactive dashboard.

    streamlit run app.py

Loads artifacts/pipeline.pkl if it exists (created by `python run_demo.py`),
otherwise runs the full pipeline once (~1-2 min) and caches it.
"""
from __future__ import annotations

import json
import os
import pickle

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from causaltwin.baselines import PredictiveBaseline
from causaltwin.discovery import DiscoveryConfig, discover, bootstrap_confidence
from causaltwin.pipeline import RCA_WINDOW, RunConfig, run_pipeline
from causaltwin.recommend import recommend
from causaltwin.simulator import ACTIONABLE, TARGET, VARIABLES
from causaltwin.twin import CausalTwin

st.set_page_config(page_title="CausalTwin", page_icon="🧬", layout="wide")

ART = os.path.join(os.path.dirname(__file__), "artifacts", "pipeline.pkl")

# ------------------------------------------------------------------ style
st.markdown("""
<style>
.block-container {padding-top: 3.2rem;}
.big-title {font-size: 2.1rem; font-weight: 800; margin-bottom: 0;}
.subtitle {color: #6b7280; margin-top: 0; font-size: 1.05rem;}
.card {border: 1px solid rgba(128,128,128,.25); border-radius: 12px; padding: 14px 16px;}
.verdict-good {color: #059669; font-weight: 700;}
.verdict-bad {color: #dc2626; font-weight: 700;}
</style>
""", unsafe_allow_html=True)

COL = {"pos": "#dc2626", "neg": "#2563eb", "node": "#111827", "lever": "#7c3aed",
       "ext": "#6b7280", "mech": "#0891b2", "symptom": "#d97706", "target": "#dc2626",
       "base": "#9ca3af", "twin": "#7c3aed", "truth": "#059669"}

ROLE = {"ambient_temp": "ext", "material_hardness": "ext", "spindle_speed": "lever",
        "feed_rate": "lever", "coolant_flow": "lever", "cabinet_fan": "lever",
        "motor_load": "mech", "tool_temp": "mech", "tool_stress": "mech",
        "vibration": "symptom", "power_draw": "symptom", "failure": "target"}
POS = {"ambient_temp": (0, 3.2), "material_hardness": (0, 0.8),
       "cabinet_fan": (1, 4.2), "coolant_flow": (1, 3.0), "spindle_speed": (1, 1.6), "feed_rate": (1, 0.3),
       "motor_load": (2, 1.0), "tool_temp": (2.4, 2.8), "power_draw": (3.1, 0.0),
       "tool_stress": (3.2, 1.9), "vibration": (4.1, 3.4), "failure": (4.3, 1.2)}


@st.cache_resource(show_spinner=False)
def load_results():
    if os.path.exists(ART):
        try:
            with open(ART, "rb") as f:
                return pickle.load(f)
        except Exception:  # cache from another library version -> rebuild
            pass
    bar = st.progress(0.0, "Learning the causal twin (first run, ~1-2 min)...")
    cfg = RunConfig.fast() if os.environ.get("CAUSALTWIN_FAST", "1") == "1" else RunConfig()
    res = run_pipeline(cfg, log=lambda m: None,
                       progress=lambda p, m: bar.progress(min(p * 0.4, 0.4), m))
    bar.empty()
    os.makedirs(os.path.dirname(ART), exist_ok=True)
    with open(ART, "wb") as f:
        pickle.dump(res, f)
    return res


def pct(x, d=0):
    return f"{x * 100:.{d}f}%"


# ------------------------------------------------------------- graph plot
def graph_figure(edges: dict, truth: set | None = None, show_truth=False, height=520):
    fig = go.Figure()
    nodes = [v for v in POS]
    drawn = set()
    for (a, b), e in edges.items():
        if a == b or a not in POS or b not in POS:
            continue
        drawn.add((a, b))
        x0, y0 = POS[a]
        x1, y1 = POS[b]
        wrong = show_truth and truth is not None and (a, b) not in truth
        color = "#f59e0b" if wrong else (COL["pos"] if e["r"] > 0 else COL["neg"])
        width = 1.5 + 9 * min(abs(e["r"]), 0.8)
        conf = e.get("confidence", 1.0)
        fig.add_annotation(x=x1, y=y1, ax=x0, ay=y0, xref="x", yref="y", axref="x", ayref="y",
                           showarrow=True, arrowhead=3, arrowsize=0.8, arrowwidth=width / 2.2,
                           arrowcolor=color, opacity=0.35 + 0.65 * conf, standoff=22, startstandoff=18)
        mx, my = (x0 * 0.45 + x1 * 0.55), (y0 * 0.45 + y1 * 0.55)
        fig.add_trace(go.Scatter(x=[mx], y=[my], mode="markers", marker=dict(size=14, opacity=0),
                                 hovertext=f"{a} → {b}<br>partial r = {e['r']:+.3f}<br>lag = {e['lag']} min"
                                           f"<br>bootstrap stability = {conf * 100:.0f}%"
                                           + ("<br><b>NOT in ground truth</b>" if wrong else ""),
                                 hoverinfo="text", showlegend=False))
    if show_truth and truth is not None:
        for (a, b) in truth - drawn:
            x0, y0 = POS[a]
            x1, y1 = POS[b]
            fig.add_trace(go.Scatter(x=[x0, x1], y=[y0, y1], mode="lines",
                                     line=dict(color="#9ca3af", dash="dot", width=2),
                                     hovertext=f"missed true edge {a} → {b}", hoverinfo="text",
                                     showlegend=False))
    for v in nodes:
        x, y = POS[v]
        c = COL[ROLE[v]]
        fig.add_trace(go.Scatter(x=[x], y=[y], mode="markers+text", text=[v.replace("_", " ")],
                                 textposition="bottom center", marker=dict(size=34 if v == TARGET else 26,
                                                                           color=c, line=dict(width=2, color="white")),
                                 hovertext=f"{v} ({ROLE[v]})", hoverinfo="text", showlegend=False))
    for name, c in [("external driver", COL["ext"]), ("controllable lever", COL["lever"]),
                    ("internal mechanism", COL["mech"]), ("symptom (sensor)", COL["symptom"]),
                    ("failure", COL["target"])]:
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", marker=dict(size=12, color=c), name=name))
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10),
                      xaxis=dict(visible=False, range=[-0.5, 4.8]), yaxis=dict(visible=False, range=[-0.6, 4.7]),
                      legend=dict(orientation="h", y=-0.02), plot_bgcolor="rgba(0,0,0,0)")
    return fig


# ================================================================== app
res = load_results()
dyn = res["dynamic"]

st.title("🧬 CausalTwin")
st.markdown('<p class="subtitle">A causal digital twin that finds <b>why</b> a machine is failing, '
            'and the <b>smallest change</b> that prevents the failure. Every prediction is checked against '
            'the plant’s known physics.</p>', unsafe_allow_html=True)

with st.sidebar:
    st.header("Twin snapshot")
    which = st.radio("Analyse", ["Current (after drift)", "Before drift"], index=0,
                     help="The plant silently changes at minute 14,000 (coolant nozzle clog + worn "
                          "spindle bearing). The twin re-learns its causal model on a sliding window.")
    R = res["current"] if which.startswith("Current") else res["before"]
    st.caption(f"Window: minute {R['start']:,} – {R['end']:,} • regime {R['regime']}")
    st.divider()
    st.markdown("**Plant:** CNC milling cell, 12 signals, 1-min resolution, "
                f"{len(res['data']):,} minutes (~{len(res['data']) / 1440:.0f} days).")
    st.markdown(f"**Ingested:** {sum(1 for _ in res['ingest_report']['sensors'])} sensor streams "
                f"with packet loss + jitter, {len(res['events']):,} log events.")
    st.markdown(f"**Pipeline runtime:** {res['runtime_s']:.0f}s")

best = R["plans"][0] if R["plans"] else None
ea = R["effect_accuracy"]
alerts = [a for a in dyn["drift"] if a["severity"] == "high"]

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Failure risk at alert moments", pct(R["recommendation"]["baseline_risk"], 1),
          help="Average per-cycle failure probability over the next 20 minutes, from the twin, "
               "at the moments where it flagged elevated risk.")
if best:
    short = " + ".join(f"{v.split('_')[0]} {'↑' if d > 0 else '↓'}{abs(d) * 100:.0f}%"
                       for v, d in best["actions"].items())
    k2.metric("Smallest fix (twin prediction)", f"-{best['reduction'] * 100:.0f}% risk", short,
              delta_color="off", help=best["label"])
    k3.metric("Verified on the real plant", f"-{best['true_reduction'] * 100:.0f}% risk",
              "target met ✔" if best["true_meets_target"] else "target missed", delta_color="off")
k4.metric("Causal confidence", f"{R['confidence']['score']:.0f}/100" if R["confidence"] else "–")
k5.metric("Graph accuracy (F1 vs truth)", f"{R['graph_metrics']['f1']:.2f}",
          f"correlation baseline {R['corr_graph_metrics']['f1']:.2f}", delta_color="off")

rc = res["config"]["regime_change_at"]
online = res.get("online", {"alarms": []})
if online["alarms"]:
    a = online["alarms"][-1]
    st.warning(f"⚠️ **Causal drift detected {a['alarm_at'] - a['change_point']} minutes after it began** "
               f"(change point: minute {a['change_point']:,}). The **{a['mechanism']}** equation of the twin "
               f"stopped matching the plant (residuals shifted {a['persistent_shift_sigma']:+.2f}σ, confirmed "
               f"by minute {a['confirmed_at']:,}), with no log entry explaining it. The twin re-learned from "
               f"post-change data only, and its advice switched.")

TAB_NAMES = [
    '🏁 Start here',
    '🎯 Recommendation',
    '💰 Business impact',
    '🕸️ Causal graph',
    '🎛️ What-if simulator',
    '⚖️ Correlation vs causation',
    '🔍 Incident root cause',
    '📈 Causal drift',
    '🏭 Plant data',
    '✅ Validation & audit',
    '🌍 Real-world benchmarks',
    '📂 Your data',
]
T = dict(zip(TAB_NAMES, st.tabs(TAB_NAMES)))

# ---------------------------------------------------------- recommendation
with T['🏁 Start here']:
    st.subheader("CausalTwin in 60 seconds")
    cl = R.get("closed_loop") or {}
    s1, s2, s3 = st.columns(3)
    with s1:
        st.markdown("##### 1 · Why is it failing?")
        st.markdown("The twin learns **cause and effect**, not correlation, from messy sensor streams and event "
                    "logs. It builds a causal graph and one equation per physical relationship.")
        if best:
            ps = R["paths"].get(next(iter(best["actions"])), [])
            if ps:
                st.markdown("**Causal path:** " + " → ".join(f"`{x}`" for x in ps[0]["path"]))
    with s2:
        st.markdown("##### 2 · What's the smallest fix?")
        if best:
            st.markdown(f"**{best['label']}**: predicted **-{best['reduction'] * 100:.0f}%** failure risk, "
                        f"**-{best['true_reduction'] * 100:.0f}%** when applied to the real plant.")
        if cl:
            c = cl["CausalTwin on alert"]
            st.markdown(f"Running the machine for {cl['days']:.0f} days with the twin in the loop: "
                        f"**{c['failure_reduction'] * 100:.0f}% fewer failure events**.")
    with s3:
        st.markdown("##### 3 · Can I trust it?")
        st.markdown(f"Causal confidence **{R['confidence']['score']:.0f}/100**. Graph F1 **{R['graph_metrics']['f1']:.2f}** "
                    f"vs the true physics. Predicted vs real effects **r = {R['effect_accuracy']['pearson_r']:.3f}**. "
                    "Placebo and hidden-confounder checks are built in.")
    st.markdown("##### The story the data tells")
    _b0 = res["before"]["baselines"]["correlation"]
    _alarm = online["alarms"][-1] if online["alarms"] else None
    _bp = res["before"]["plans"][0]["label"] if res["before"]["plans"] else "–"
    _np = res["current"]["plans"][0]["label"] if res["current"]["plans"] else "–"
    st.markdown(
        "1. A CNC cell has frequent tool-edge failures. Operators turn up the **coolant** and the **cabinet fan** on hot "
        "days, so both look *correlated* with failure. A correlation dashboard advises "
        f"**{_b0['choice'].replace('+', ' ↑').replace('-', ' ↓')}**, which on the real plant changes failure risk by "
        f"**{-_b0['true_reduction_at_10pct'] * 100:+.0f}%** (see *Correlation vs causation*).\n"
        f"2. CausalTwin separates cause from coincidence. Before the change its cheapest fix is **{_bp}**. "
        "The fan does nothing.\n"
        + (f"3. At minute {_alarm['change_point']:,} the coolant nozzle silently clogs. The twin notices **within "
           f"{_alarm['alarm_at'] - _alarm['change_point']} minutes** that its {_alarm['mechanism']} equation no longer "
           f"holds, re-learns, and switches its advice to **{_np}** (*Causal drift*).\n" if _alarm else "")
        + "4. Every claim is checked against the true plant physics (*Validation*), on real hardware data "
        "(*Real-world benchmarks*), and in money (*Business impact*).")
    st.markdown("##### Where to look")
    g1, g2 = st.columns(2)
    g1.markdown("- **Recommendation**: the smallest fix, with its causal path and confidence\n"
                "- **Business impact**: failures avoided and money saved per month\n"
                "- **What-if simulator**: move any lever, compared with the real plant and predictive ML\n"
                "- **Causal graph**: discovered cause-and-effect, with a ground-truth overlay")
    g2.markdown("- **Correlation vs causation**: why predictive AI gives the wrong advice\n"
                "- **Incident root cause**: would *this* failure have happened if…?\n"
                "- **Causal drift**: detects that the machine itself changed\n"
                "- **Real-world benchmarks**: SKAB hardware and Tennessee Eastman")
    rp = os.path.join(os.path.dirname(ART), "report.md")
    d1, d2 = st.columns(2)
    if os.path.exists(rp):
        with open(rp) as f:
            d1.download_button("⬇ Download the full benchmark report (Markdown)", f.read(),
                               file_name="causaltwin_report.md")
    rj = os.path.join(os.path.dirname(ART), "results.json")
    if os.path.exists(rj):
        with open(rj) as f:
            d2.download_button("⬇ Download all metrics (JSON)", f.read(), file_name="causaltwin_results.json")

with T['💰 Business impact']:
    cl = R.get("closed_loop") or {}
    if not cl:
        st.info("Closed-loop results are not available for this snapshot.")
    else:
        from causaltwin.impact import money
        st.subheader("Let the twin run the machine")
        st.caption(f"The ground-truth plant runs for {cl['days']:.0f} days, {cl['worlds']} times with independent "
                   "futures, under four operating policies with identical random disturbances. Under "
                   "*CausalTwin on alert*, the twin applies its plan only when its own failure hazard crosses the "
                   "alert threshold, holds it 20 minutes, then releases.")
        pols = ["no action", "CausalTwin on alert", "plan always on", "correlation advice on alert"]
        fpd = [cl[p]["failures_per_day"] for p in pols]
        lo = [cl[p]["failures_per_day_ci"][0] for p in pols]
        hi = [cl[p]["failures_per_day_ci"][1] for p in pols]
        fig = go.Figure(go.Bar(x=pols, y=fpd, error_y=dict(type="data", symmetric=False,
                                                         array=np.array(hi) - np.array(fpd),
                                                         arrayminus=np.array(fpd) - np.array(lo)),
                               marker_color=["#9ca3af", COL["twin"], "#a78bfa", "#f59e0b"],
                               text=[f"{v:.0f}" for v in fpd], textposition="inside", insidetextanchor="start"))
        fig.update_layout(height=360, yaxis_title="failure events per day (10th-90th pct)",
                          margin=dict(l=10, r=10, t=10, b=10))
        c1, c2 = st.columns([3, 2])
        with c1:
            st.plotly_chart(fig)
        with c2:
            rows = [{"policy": p, "failures/day": round(cl[p]["failures_per_day"], 1),
                     "vs no action": "–" if p == "no action" else
                     (f"{-cl[p]['failure_reduction'] * 100:+.0f}%" if abs(cl[p]["failure_reduction"]) >= 0.005 else "no change"),
                     "time intervening": f"{cl[p]['time_intervening'] * 100:.0f}%",
                     "throughput lost": f"{cl[p]['throughput_lost'] * 100:.1f}%"} for p in pols]
            st.dataframe(pd.DataFrame(rows), hide_index=True)
        st.markdown("##### What is it worth? (adjust for your shop floor)")
        a1, a2, a3 = st.columns(3)
        cpf = a1.number_input("Cost per failure event (tool insert + scrap), ₹", 0, 100000, 800, 100)
        dtm = a2.number_input("Downtime per event (minutes)", 0, 240, 3, 1)
        vph = a3.number_input("Production value per machine-hour, ₹", 0, 100000, 3000, 250)
        m = money(cl, cpf, dtm, vph)
        mrows = [{"policy": k, "failures avoided / month": f"{v['failures_avoided']:,.0f}",
                  "savings": f"₹{v['failure_savings']:,.0f}", "throughput cost": f"₹{v['throughput_cost']:,.0f}",
                  "running cost": f"₹{v['running_cost']:,.0f}", "net / month": f"₹{v['net']:,.0f}"}
                 for k, v in m.items() if k != "best_policy"]
        st.dataframe(pd.DataFrame(mrows), hide_index=True)
        bp = m["best_policy"]
        st.success(f"**Best policy at these prices: {bp}**, net ₹{m[bp]['net']:,.0f} per machine per month."
                   if bp != "no action" else "At these prices no intervention pays off.")
        st.caption("A correlation-driven policy can lose money: it acts confidently on the wrong lever. "
                   "Throughput elasticity: feed 1.0, spindle 0.6 (% output per % change). Coolant costs ₹2 per % per hour.")

with T['🎯 Recommendation']:
    c1, c2 = st.columns([3, 2])
    with c1:
        st.subheader("Minimal intervention")
        st.markdown(R["narrative"])
        if R["plans"]:
            rows = [{"plan": p["label"], "type": p["kind"], "operational cost": round(p["cost"], 1),
                     "predicted risk ↓": pct(p["reduction"]), "90% CI": f"{pct(p['ci'][0])} – {pct(p['ci'][1])}",
                     "P(meets target)": pct(p["prob_success"]),
                     "actual risk ↓ (ground truth)": pct(p["true_reduction"])} for p in R["plans"]]
            st.dataframe(pd.DataFrame(rows), hide_index=True)
            st.caption(f"Target: cut risk by ≥{pct(R['recommendation']['target'])}. Plans are ranked by "
                       "operational cost (slowing the spindle costs throughput, extra coolant is cheap). "
                       "The last column applies each plan to the real simulated plant.")
    with c2:
        st.subheader("Every lever at a 10% change")
        lv = pd.DataFrame(R["recommendation"]["levers"])
        lv["key"] = lv["lever"] + lv["direction"].map({"increase": " ↑", "reduce": " ↓"})
        lv["true"] = [R["lever_true"][l + ("+" if d == "increase" else "-")]
                      for l, d in zip(lv["lever"], lv["direction"])]
        lv = lv.sort_values("risk_reduction_at_10pct")
        fig = go.Figure()
        fig.add_bar(y=lv["key"], x=lv["risk_reduction_at_10pct"] * 100, orientation="h", name="twin prediction",
                    marker_color=COL["twin"])
        fig.add_bar(y=lv["key"], x=lv["true"] * 100, orientation="h", name="ground truth",
                    marker_color=COL["truth"], opacity=0.55)
        fig.update_layout(barmode="group", height=420, margin=dict(l=10, r=10, t=10, b=10),
                          xaxis_title="failure-risk reduction (%)  ← harmful | helpful →",
                          legend=dict(orientation="h", y=1.08))
        st.plotly_chart(fig)
    if R["confidence"]:
        st.subheader("Why you can trust it")
        cc = R["confidence"]["components"]
        labels = {"graph_stability": "Causal path stability", "effect_precision": "Effect precision",
                  "target_probability": "P(plan meets target)", "refutations": "Refutation tests",
                  "hidden_confounding": "No hidden confounding"}
        cols = st.columns(len(cc))
        for col, (k, v) in zip(cols, cc.items()):
            col.metric(labels.get(k, k), f"{v * 100:.0f}%")
        hc = R.get("hidden_confounding")
        if hc is not None:
            if hc["clean"]:
                st.success("Hidden-confounder check passed: the errors of all structural equations are "
                           "mutually uncorrelated, so there's no sign of an unmeasured common cause.")
            else:
                st.warning("Possible unmeasured common cause between: " + ", ".join(
                    f"{f['a']} & {f['b']} (residual r={f['residual_corr']:+.2f})" for f in hc["suspect_pairs"]))
        st.caption("Path stability: how often each edge on the causal path is re-discovered on bootstrap "
                   "resamples. Refutations: a placebo sensor must not be found causal, and twins learned on "
                   "the two halves of the data must agree on the effect.")

    ex = R.get("experiment")
    if ex:
        with st.expander("🧪 Does the twin know enough? (active experiment design)", expanded=False):
            st.markdown(ex["verdict"])
            er = [{"lever": p["lever"], "effect of +5%": f"{p['effect_at_5pct']['+'] * 100:+.1f}%",
                   "effect of -5%": f"{p['effect_at_5pct']['-'] * 100:+.1f}%",
                   "model uncertainty (±pp)": round(p["epistemic_sd"] * 100, 1),
                   "safe dither": f"±{p['dither_pct']}%",
                   "hours to halve uncertainty": round(p["minutes_to_halve_uncertainty"] / 60, 1)}
                  for p in ex["proposals"]]
            st.dataframe(pd.DataFrame(er), hide_index=True)
            st.caption("Uncertainty = spread of each lever's effect across the 5 bootstrap models. When it's large, the "
                       "twin proposes a small, safe back-and-forth test (dithering) on that lever instead of guessing.")
    with st.expander("Re-optimise with a different target"):
        tgt = st.slider("Required risk reduction", 0.2, 0.7, float(R["recommendation"]["target"]), 0.05)
        if st.button("Search minimal plan", type="primary"):
            twin = R["twin"]
            hist = twin.history_at(R["window_df"], R["alert_starts"])
            with st.spinner("Simulating all levers and combinations..."):
                rr = recommend(twin, hist, ACTIONABLE, target=tgt, n_samples=30)
            if rr["plans"]:
                st.dataframe(pd.DataFrame([{"plan": p.label(), "cost": round(p.cost, 1),
                                            "predicted risk ↓": pct(p.reduction),
                                            "P(meets target)": pct(p.prob_success)} for p in rr["plans"]]),
                             hide_index=True)
            else:
                st.error("No plan within ±25% per lever reaches that target.")

# ------------------------------------------------------------ causal graph
with T['🕸️ Causal graph']:
    c1, c2 = st.columns([3, 1])
    with c2:
        show_truth = st.toggle("Overlay ground truth", value=False,
                               help="Orange = discovered edge not in the true physics, dotted = true edge the twin missed.")
        snap_ix = st.select_slider("Time window (dynamic graph)",
                                   options=list(range(len(dyn["snapshots"]))),
                                   value=len(dyn["snapshots"]) - 1 if which.startswith("Current") else 4,
                                   format_func=lambda i: f"{dyn['snapshots'][i]['start']:,}–{dyn['snapshots'][i]['end']:,}")
        use_snap = st.toggle("Show the rolling-window graph", value=False)
        gm = R["graph_metrics"]
        st.metric("Precision", f"{gm['precision']:.2f}")
        st.metric("Recall", f"{gm['recall']:.2f}")
        st.metric("Structural Hamming distance", gm["shd"])
        st.caption("Red edge: raising the cause raises the effect. Blue edge: raising the cause lowers it. "
                   "Width = strength (partial correlation). Fade = lower bootstrap stability.")
    with c1:
        if use_snap:
            s = dyn["snapshots"][snap_ix]
            reg = s["regime"]
            from causaltwin.simulator import true_graph
            st.plotly_chart(graph_figure(s["edges"], true_graph(reg) if reg else None, show_truth and reg > 0))
            if reg == 0:
                st.info("This window straddles the regime change: the plant is mid-transition.")
        else:
            st.plotly_chart(graph_figure(R["graph"].edges, R["true_edges"], show_truth))
    st.markdown("##### Edge list")
    ef = R["graph"].to_frame()
    if len(ef):
        ef["in ground truth"] = [(a, b) in R["true_edges"] for a, b in zip(ef.cause, ef.effect)]
        st.dataframe(ef[["cause", "effect", "lag", "r", "q", "confidence", "in ground truth"]].round(4),
                     hide_index=True)

# --------------------------------------------------------------- what-if
with T['🎛️ What-if simulator']:
    st.subheader("What-if simulator")
    st.caption("Move any lever. The twin rolls the plant forward 20 minutes from each high-risk moment "
               "(Monte-Carlo, 5-model ensemble), holding the lever at the chosen offset from where it would "
               "naturally have been.")
    cols = st.columns(len(ACTIONABLE))
    shifts = {}
    default = {v: int(round(d * 100)) for v, d in (best["actions"].items() if best else [])}
    for col, v in zip(cols, ACTIONABLE):
        d = col.slider(f"{v} (%)", -25, 25, default.get(v, 0), 1, key=f"wi_{which}_{v}")
        if d:
            shifts[v] = d / 100
    verify = st.checkbox("Also verify against the real plant (ground truth)", value=True)
    compare_ml = st.checkbox("Compare with a predictive-ML what-if (edit model inputs)", value=True)
    if st.button("▶ Simulate", type="primary") or st.session_state.get("wi_for") != which:
        st.session_state["wi_for"] = which
        twin, w, starts = R["twin"], R["window_df"], R["alert_starts"]
        hist = twin.history_at(w, starts)
        risk, paths = twin.simulate(hist, [{}, {v: ("shift", d) for v, d in shifts.items()}],
                                    horizon=20, n_samples=40, return_paths=True)
        out = {"shifts": dict(shifts), "risk": risk, "paths": paths}
        if verify:
            from causaltwin.simulator import PlantSimulator, PlantParams
            sim = PlantSimulator(params=PlantParams(regime_change_at=res["config"]["regime_change_at"]),
                                 seed=res["config"]["seed"])
            tr = sim.true_intervention_risk(res["truth"], list(starts + R["start"]), [{}, dict(shifts)])
            out["true"] = float(1 - tr[:, 1].mean() / tr[:, 0].mean())
        if compare_ml and shifts:
            pb = PredictiveBaseline(TARGET, 20).fit(w)
            s2 = w.iloc[starts]
            base_p = pb.model.predict_proba(s2[pb.features])[:, 1].mean()
            s3 = s2.copy()
            for v, d in shifts.items():
                s3[v] = s3[v] * (1 + d)
            out["ml"] = float(1 - pb.model.predict_proba(s3[pb.features])[:, 1].mean() / base_p)
        st.session_state["wi_last"] = out
    out = st.session_state["wi_last"]
    risk = out["risk"]
    red = 1 - risk[1].mean() / risk[0].mean()
    per_start = 1 - risk[1].mean(axis=1) / np.maximum(risk[0].mean(axis=1), 1e-9)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Risk without change", pct(risk[0].mean(), 1))
    m2.metric("Risk with change", pct(risk[1].mean(), 1), f"{-red * 100:+.0f}%", delta_color="inverse")
    if "true" in out:
        m3.metric("Real plant (ground truth)", f"{-out['true'] * 100:+.0f}%", delta_color="off")
    if "ml" in out:
        m4.metric("Predictive-ML what-if says", f"{-out['ml'] * 100:+.0f}%", delta_color="off",
                  help="A gradient-boosting failure predictor (good AUC) with its inputs edited. "
                       "It confuses correlation with causation.")
    V = R["twin"].variables
    fig = make_subplots(rows=1, cols=3, subplot_titles=["motor_load", "tool_temp", "tool_stress"])
    for i, v in enumerate(["motor_load", "tool_temp", "tool_stress"]):
        j = V.index(v)
        for s, name, c in [(0, "no change", COL["base"]), (1, "with change", COL["twin"])]:
            arr = out["paths"][s, :, :, :, j].reshape(-1, out["paths"].shape[3])
            mu, lo, hi = arr.mean(0), np.percentile(arr, 10, 0), np.percentile(arr, 90, 0)
            x = np.arange(1, len(mu) + 1)
            fig.add_trace(go.Scatter(x=np.r_[x, x[::-1]], y=np.r_[hi, lo[::-1]], fill="toself",
                                     fillcolor=c, opacity=0.15, line=dict(width=0), showlegend=False,
                                     hoverinfo="skip"), row=1, col=i + 1)
            fig.add_trace(go.Scatter(x=x, y=mu, line=dict(color=c, width=3), name=name,
                                     showlegend=(i == 0)), row=1, col=i + 1)
    fig.update_layout(height=330, margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-0.15))
    fig.update_xaxes(title_text="minutes ahead")
    st.plotly_chart(fig)
    st.caption(f"Effect is consistent across {len(per_start)} alert moments: "
               f"{(per_start > 0).mean() * 100:.0f}% of them improve (median {np.median(per_start) * 100:.0f}%).")

# ------------------------------------------------- correlation vs causation
with T['⚖️ Correlation vs causation']:
    st.subheader("Why predictive AI gives the wrong advice here")
    b = R["baselines"]
    names = {"correlation": "Correlation analysis", "predictive_ml": f"Predictive ML (AUC {b['predictive_ml']['auc']:.2f})",
             "causal_twin": "CausalTwin"}
    rows = []
    for k in ["correlation", "predictive_ml", "causal_twin"]:
        ch = b[k]["choice"]
        rows.append({"method": names[k], "advice (10% change)": ch.replace("+", " ↑").replace("-", " ↓"),
                     "actual risk change": b[k]["true_reduction_at_10pct"]})  # >0 = risk reduced
    df_b = pd.DataFrame(rows)
    c1, c2 = st.columns([2, 3])
    with c1:
        fig = go.Figure(go.Bar(x=df_b["method"], y=df_b["actual risk change"] * 100,
                               marker_color=["#f59e0b", "#f59e0b", COL["twin"]],
                               text=[f"{v * 100:+.0f}%" for v in df_b["actual risk change"]], textposition="outside"))
        fig.add_hline(y=0, line_color="gray")
        fig.update_layout(height=380, yaxis_title="true failure-risk reduction (%)  ↑ better",
                          margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig)
    with c2:
        st.dataframe(df_b.rename(columns={"actual risk change": "actual failure risk"}).assign(
                     **{"actual failure risk": df_b["actual risk change"].map(lambda v: f"{-v * 100:+.0f}%")}),
                     hide_index=True)
        corr = {k: v for k, v in R["baselines"]["predictive_ml"]["importance"].items()}
        st.markdown(f"* **Correlation** picks `{b['correlation']['choice']}` because "
                    f"{b['correlation']['rationale']}.")
        st.markdown(f"* **Predictive ML** forecasts failures well, but editing its inputs is not an intervention. "
                    f"It recommends `{b['predictive_ml']['choice']}`.")
        st.markdown(f"* **CausalTwin** recommends `{b['causal_twin']['choice']}`, the lever with the largest "
                    f"*interventional* effect.")
    st.markdown("##### Correlation with failure vs causal effect, for each lever")
    from causaltwin.baselines import correlations
    cr = correlations(R["window_df"], TARGET, 20)
    pts = []
    for v in ACTIONABLE:
        pts.append({"lever": v, "corr": cr[v], "effect": R["lever_true"][v + "+"]})
    pf = pd.DataFrame(pts)
    fig = go.Figure(go.Scatter(x=pf["corr"], y=-pf["effect"] * 100, mode="markers+text", text=pf["lever"],
                               textposition="top center", marker=dict(size=16, color=COL["lever"])))
    fig.add_hline(y=0, line_dash="dot")
    fig.add_vline(x=0, line_dash="dot")
    fig.update_layout(height=360, xaxis_title="correlation with upcoming failure",
                      yaxis_title="true risk change when increased 10% (%)", margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig)
    st.caption("Coolant flow is positively correlated with failure (operators raise it on hot days), yet raising "
               "it *prevents* failure while the nozzle works. The cabinet fan is correlated just as strongly "
               "but does nothing. Only an interventional model separates these cases.")

# ------------------------------------------------------- incident RCA
with T['🔍 Incident root cause']:
    st.subheader("Counterfactual root-cause analysis of real failures")
    st.caption("Abduction → action → prediction: the twin recovers the hidden noise that reproduces the "
               "observed 2 hours before the failure, changes one cause to its typical level, and replays history.")
    inc = R["incidents"]
    if inc:
        strongest = int(np.argmax([max([c["attribution"] for c in x["causes"] if c["role"] != "mechanism"] or [0])
                                   for x in inc]))
        i = st.selectbox("Failure incident", range(len(inc)), index=strongest,
                         format_func=lambda k: f"minute {inc[k]['abs_t']:,}  (root driver: {inc[k]['root_cause']})")
        x = inc[i]
        t = x["t"]
        df_all = pd.DataFrame(x["causes"])
        df_c = df_all[df_all["role"] != "mechanism"].reset_index(drop=True)
        mech_rows = df_all[df_all["role"] == "mechanism"]
        st.markdown("**Proximal mechanism at the failure:** " + ", ".join(
            f"`{r.variable}` {r.observed:.1f} (typical {r.typical:.1f})" for r in mech_rows.itertuples()))
        c1, c2 = st.columns([3, 2])
        with c1:
            fig = go.Figure(go.Bar(y=df_c["variable"], x=df_c["attribution"] * 100, orientation="h",
                                   marker_color=[COL["lever"] if r == "lever" else COL["ext"] for r in df_c["role"]]))
            fig.update_layout(height=320, xaxis_title="failure probability removed if this had been typical (pp)",
                              yaxis=dict(autorange="reversed"), margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fig)
        with c2:
            show = df_c[["variable", "role", "observed", "typical", "p_fail_factual", "p_fail_cf"]].copy()
            show.columns = ["root driver", "role", "observed", "typical", "P(fail) actual", "P(fail) if typical"]
            st.dataframe(show.round(3), hide_index=True)
        cf = R["twin"].counterfactual(R["window_df"], t, {x["root_cause"]: ("set", float(R["window_df"][x["root_cause"]].median()))},
                                      window=RCA_WINDOW)
        fig = go.Figure()
        fig.add_scatter(y=cf["hazard_factual"], name="what happened", line=dict(color=COL["pos"], width=3))
        fig.add_scatter(y=cf["hazard_cf"], name=f"if {x['root_cause']} had been typical",
                        line=dict(color=COL["truth"], width=3, dash="dash"))
        fig.update_layout(height=280, yaxis_title="failure probability", xaxis_title="minutes (failure at the right edge)",
                          margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=1.1))
        st.plotly_chart(fig)
    else:
        st.info("No failures in this window.")

# ----------------------------------------------------------- drift
with T['📈 Causal drift']:
    st.subheader("1 · Fast drift detection: CUSUM on the twin's own structural equations")
    st.caption("Each physical equation of the twin (motor load, tool temperature, tool stress, vibration, power) "
               "predicts the next minute. If the plant's physics change, that equation's errors stop averaging "
               "zero. A two-sided CUSUM raises an alarm. The alarm is confirmed only if the shift persists for "
               "~20 h and the plant is not merely operating outside the range the twin has seen.")
    zres = online.get("residuals")
    if online["alarms"] and zres is not None:
        a = online["alarms"][-1]
        cA, cB, cC, cD = st.columns(4)
        cA.metric("Detection delay", f"{a['alarm_at'] - a['change_point']} min",
                  f"rolling-window method: {max(0, (alerts[0]['window_end'] - rc)) if alerts else '–'} min",
                  delta_color="off")
        cB.metric("Estimated change point", f"minute {a['change_point']:,}")
        cC.metric("Broken equation", a["mechanism"])
        cD.metric("False alarms (whole history)", len(online["alarms"]) - 1)
        mech = a["mechanism"]
        lo_, hi_ = max(0, a["change_point"] - 3000), min(len(res["data"]), a["change_point"] + 3000)
        zz = zres[mech].loc[lo_:hi_].clip(-3, 3).rolling(120, min_periods=1).mean()
        fig = go.Figure()
        fig.add_scatter(x=zz.index, y=zz.values, name=f"{mech} equation error (2 h mean, σ)",
                        line=dict(color=COL["mech"], width=2))
        fig.add_hline(y=0, line_color="gray")
        fig.add_vline(x=a["change_point"], line_dash="dash", line_color=COL["pos"],
                      annotation_text="estimated change point", annotation_position="top left")
        fig.add_vline(x=a["alarm_at"], line_dash="dot", line_color="#f59e0b",
                      annotation_text="alarm", annotation_position="bottom right")
        fig.update_layout(height=300, xaxis_title="minute", yaxis_title="standardised error",
                          margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=1.15))
        st.plotly_chart(fig)
        if online.get("transients"):
            st.caption(f"{len(online['transients'])} short excursions were checked and correctly *not* reported "
                       "as drift (the plant briefly ran outside the twin's learned operating envelope).")
    st.subheader("2 · The twin keeps learning: causal effect of each lever over time")
    snaps = dyn["snapshots"]
    fig = go.Figure()
    keys = [k for k in snaps[0]["effects"] if k.endswith("-10%") or k.startswith("coolant_flow+")
            or k.startswith("cabinet_fan+")]
    keys = ["spindle_speed-10%", "feed_rate-10%", "coolant_flow+10%", "cabinet_fan+10%"]
    colors = ["#7c3aed", "#0891b2", "#2563eb", "#9ca3af"]
    for k, c in zip(keys, colors):
        fig.add_scatter(x=[s["end"] for s in snaps], y=[s["effects"][k] * 100 for s in snaps], name=k,
                        mode="lines+markers", line=dict(width=3, color=c))
    fig.add_vline(x=rc, line_dash="dash", line_color=COL["pos"],
                  annotation_text="true (unlogged) mechanism change", annotation_position="top left")
    for a in alerts:
        fig.add_vline(x=a["window_end"], line_dash="dot", line_color="#f59e0b")
    fig.update_layout(height=420, xaxis_title="end of learning window (minute)",
                      yaxis_title="predicted failure-risk reduction (%)", margin=dict(l=10, r=10, t=30, b=10),
                      legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(fig)
    st.caption("Before the change, coolant is a real (if modest) lever and lowering the feed rate is the best fix. "
               "After the nozzle clogs, coolant stops working and the worn bearing makes spindle speed the "
               "dominant cause, so the twin switches its advice. Orange dotted line = the twin's drift alert, "
               "raised without any log entry explaining the change.")
    st.markdown("##### Drift alerts")
    for a in dyn["drift"]:
        if a["severity"] == "low":
            continue
        with st.expander(f"{'🔴' if a['severity'] == 'high' else '🟠'} minute {a['window_end']:,} — {', '.join(a['kinds'])}"):
            if a["added"]:
                st.write("New causal edges:", [f"{e[0][0]} → {e[0][1]} (r={e[1]:+.2f})" for e in a["added"]])
            if a["removed"]:
                st.write("Vanished causal edges:", [f"{e[0][0]} → {e[0][1]} (was r={e[1]:+.2f})" for e in a["removed"]])
            if a["effect_changes"]:
                st.write("Lever effects changed:", [f"{k}: {x * 100:+.0f}% → {y * 100:+.0f}%" for k, x, y in a["effect_changes"]])
            st.write(f"Best lever: **{a['best_lever_before']}** → **{a['best_lever_after']}**")
    met = [{"window": f"{s['start']:,}–{s['end']:,}", "regime": {0: "transition", 1: "1", 2: "2"}[s["regime"]],
            "edges": len(s["edge_set"]), "F1 vs truth": s.get("metrics", {}).get("f1")} for s in snaps]
    st.dataframe(pd.DataFrame(met), hide_index=True)

# ------------------------------------------------------------- data
with T['🏭 Plant data']:
    st.subheader("Heterogeneous input data")
    rep = res["ingest_report"]
    st.markdown("Raw input: **long-format sensor streams** with different sampling rates, timestamp jitter, "
                "and packet loss, plus an **event log** (material batch changes, tool failures, maintenance notes). "
                "Ingestion aligns them onto one 1-minute grid.")
    c1, c2 = st.columns([2, 1])
    with c1:
        dd = res["data"]
        sel = st.multiselect("Signals", VARIABLES, ["tool_temp", "coolant_flow", "spindle_speed"])
        lo, hi = st.slider("Minutes", 0, len(dd), (max(0, rc - 1500), min(len(dd), rc + 1500)), 100)
        fig = make_subplots(rows=len(sel) + 1, cols=1, shared_xaxes=True, vertical_spacing=0.03)
        for i, v in enumerate(sel):
            fig.add_scatter(x=np.arange(lo, hi), y=dd[v].values[lo:hi], name=v, line=dict(width=1), row=i + 1, col=1)
            fig.update_yaxes(title_text=v, row=i + 1, col=1)
        fpos = np.where(dd[TARGET].values[lo:hi] > 0)[0] + lo
        fig.add_scatter(x=fpos, y=np.ones(len(fpos)), mode="markers", marker=dict(color=COL["pos"], symbol="x"),
                        name="tool failure", row=len(sel) + 1, col=1)
        fig.update_yaxes(title_text="failure", row=len(sel) + 1, col=1, range=[0, 1.5])
        fig.add_vline(x=rc, line_dash="dash", line_color=COL["pos"])
        fig.update_layout(height=170 * (len(sel) + 1), margin=dict(l=10, r=10, t=10, b=10), showlegend=False)
        st.plotly_chart(fig)
    with c2:
        st.markdown("**Sensor stream quality**")
        st.dataframe(pd.DataFrame(rep["sensors"]).T.rename(columns={"raw_coverage": "coverage",
                                                                      "median_interval_s": "median interval (s)"}))
        st.markdown("**Event log**")
        st.dataframe(res["events"].head(200), hide_index=True, height=260)

# --------------------------------------------------------- validation
with T['✅ Validation & audit']:
    st.subheader("Validation against the ground-truth plant")
    c1, c2, c3 = st.columns(3)
    for col, key, title in [(c1, "before", "Before drift"), (c2, "current", "After drift")]:
        X = res[key]
        e = X["effect_accuracy"]
        with col:
            st.markdown(f"**{title}**")
            st.markdown(f"* Causal graph F1: **{X['graph_metrics']['f1']:.2f}** "
                        f"(correlation graph: {X['corr_graph_metrics']['f1']:.2f})")
            st.markdown(f"* Predicted vs true lever effects: Pearson **r = {e['pearson_r']:.3f}**, "
                        f"mean abs. error **{e['mae_pct_points']:.1f} pp**")
            st.markdown(f"* Direction correct for material levers: **{e['sign_accuracy'] * 100:.0f}%** "
                        f"({e['n_material_levers']} levers)")
            st.markdown(f"* Best lever, predicted vs true: `{e['best_lever_pred']}` / `{e['best_lever_true']}`")
            ok = sum(p["true_meets_target"] for p in X["plans"])
            st.markdown(f"* Recommended plans that met the target on the real plant: **{ok}/{len(X['plans'])}**")
            st.markdown(f"* Placebo test: **{'passed' if X['placebo']['passed'] else 'FAILED'}**; "
                        f"split-half effect gap: **{X['split_gap'] * 100:.1f} pp**")
    with c3:
        allp = [(R2["lever_pred"][k], R2["lever_true"][k], n) for n, R2 in
                [("before", res["before"]), ("after", res["current"])] for k in R2["lever_pred"]]
        fig = go.Figure()
        for n, c in [("before", COL["mech"]), ("after", COL["lever"])]:
            pp = [a for a in allp if a[2] == n]
            fig.add_scatter(x=[a[0] * 100 for a in pp], y=[a[1] * 100 for a in pp], mode="markers",
                            name=f"{n} drift", marker=dict(size=11, color=c))
        fig.add_scatter(x=[-100, 70], y=[-100, 70], mode="lines", line=dict(dash="dot", color="gray"), name="perfect")
        fig.update_layout(height=320, xaxis_title="twin-predicted risk reduction (%)",
                          yaxis_title="true risk reduction (%)", margin=dict(l=10, r=10, t=10, b=10),
                          legend=dict(orientation="h", y=-0.25))
        st.plotly_chart(fig)
    st.caption("Points sit on the diagonal: the twin's interventional predictions match what the real plant does. "
               "Recommendations are searched with a 5-point safety margin, so plans that clear the target in the "
               "twin also clear it on the real plant.")
    st.markdown("##### Machine-readable decision trace")
    trace = {
        "window": [R["start"], R["end"]],
        "recommendation": best and {k: best[k] for k in ["actions", "cost", "risk_before", "risk_after",
                                                          "reduction", "ci", "prob_success", "true_reduction"]},
        "causal_paths": {v: R["paths"][v][:2] for v in (best["actions"] if best else [])},
        "confidence": R["confidence"], "placebo": R["placebo"], "split_half_gap": R["split_gap"],
        "levers": R["recommendation"]["levers"],
        "graph": [{"cause": a, "effect": b, **{k: round(v, 4) if isinstance(v, float) else v for k, v in e.items()}}
                  for (a, b), e in R["graph"].edges.items() if a != b],
    }
    js = json.dumps(trace, indent=2, default=float)
    st.download_button("⬇ Download decision trace (JSON)", js, file_name="causaltwin_trace.json")
    with st.expander("Preview"):
        st.code(js[:4000], language="json")

# ------------------------------------------------------- real-world
with T['🌍 Real-world benchmarks']:
    BJ = os.path.join(os.path.dirname(ART), "benchmarks.json")
    if not os.path.exists(BJ):
        st.info("Run `python -m causaltwin.benchmarks.fetch` then `python run_benchmarks.py` to populate this tab.")
    else:
        with open(BJ) as f:
            B = json.load(f)
        st.subheader("Does it work beyond our simulator?")
        st.markdown("The same engine, unchanged, on two public benchmarks that are not ours, plus stress tests "
                    "where we deliberately break its assumptions. Results are reported as they came out, "
                    "including where a classic method does as well or better.")
        sk, tp = B["skab"], B["tep"]
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### SKAB: real pump-testbed hardware")
            st.caption("34 runs with physically induced faults (valve closures, leaks, rotor imbalance, cavitation, "
                       "hot water). Official protocol: learn from the first 400 s of each run, score the rest.")
            lb = dict(sk["leaderboard"])
            lb["CausalTwin (ours)"] = [sk["f1"], sk["far"], sk["mar"]]
            items = sorted(lb.items(), key=lambda kv: kv[1][0])
            fig = go.Figure(go.Bar(x=[v[0] for _, v in items], y=[k for k, _ in items], orientation="h",
                                   marker_color=[COL["twin"] if "ours" in k else "#9ca3af" for k, _ in items],
                                   text=[f"{v[0]:.2f}" for _, v in items], textposition="outside"))
            fig.update_layout(height=380, xaxis=dict(range=[0, 1], title="F1 (published leaderboard)"),
                              margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fig)
            lt, lr = sk["localisation_twin"], sk["localisation_raw_deviation"]
            st.markdown(f"* Detection F1 **{sk['f1']:.2f}**: on par with the best published (0.78, deep autoencoders), "
                        f"without deep learning. False-alarm rate {sk['far']:.0f}% is high, and it's the main weakness.")
            st.markdown(f"* Which sensor first broke physics: expected sensor ranked 1st in **{lt['top1']}/{lt['runs']}** "
                        f"runs, top-3 in **{lt['top3']}/{lt['runs']}** (raw-deviation baseline: {lr['top1']} / {lr['top3']}).")
        with c2:
            st.markdown("#### Tennessee Eastman: industrial standard")
            st.caption("52-variable chemical plant under closed-loop control; 9 faults with a documented physical "
                       "location. Twin learned from normal data only.")
            rows = []
            for f, r in tp["faults"].items():
                rows.append({"fault": f"IDV{f}", "twin": "✅" if r["twin_hit1"] else ("◐" if r["twin_hit3"] else "❌"),
                             "PCA": "✅" if r["pca_hit1"] else ("◐" if r["pca_hit3"] else "❌"),
                             "description": r["description"], "twin top-3": ", ".join(r["twin_top3"]),
                             "PCA top-3": ", ".join(r["pca_top3"])})
            st.dataframe(pd.DataFrame(rows), hide_index=True, height=360)
            st.caption("✅ true root cause ranked 1st · ◐ in top 3 · ❌ missed")
            sm = tp["summary"]
            st.markdown(f"* Root cause ranked 1st: **{sm['twin_root_cause_top1']}/9** (PCA contribution: "
                        f"{sm['pca_root_cause_top1']}/9); top-3: **{sm['twin_root_cause_top3']}/9** (PCA {sm['pca_root_cause_top3']}/9).")
            st.markdown(f"* 52 equations + causal graph ({tp['n_edges']} edges) learned in **{tp['fit_seconds']:.0f} s** on a laptop CPU.")
            st.markdown(f"* Detection: PCA's statistic is better here (rate {sm['pca_mean_detection_rate']:.2f} vs "
                        f"{sm['twin_mean_detection_rate']:.2f}). Use the twin for *why*, and any detector for *when*.")
        st.markdown("#### Stress tests: breaking the assumptions on purpose")
        srows = []
        for name, r in B["stress"].items():
            srows.append({"scenario": name, "graph F1": r["graph_f1"], "effect r": r["effect_r"],
                          "effect error (pp)": r["effect_mae_pp"], "best lever right": "✅" if r["best_lever_correct"] else "❌",
                          "hidden-confounder alarm": "; ".join(f"{a['a']}–{a['b']}" for a in r["confounder_alarm"]) or "—"})
        st.dataframe(pd.DataFrame(srows), hide_index=True)
        st.caption("A hidden confounder (ambient temperature) is caught by the residual-correlation alarm on exactly the "
                   "pair it corrupts. A hidden persistent driver (material hardness) is NOT caught and misleads the twin. "
                   "That's an honest limitation: such drivers must be logged (here they come from the batch event log).")

# ------------------------------------------------------------ your data
with T['📂 Your data']:
    st.subheader("Run CausalTwin on your own time series")
    st.markdown("Upload a wide CSV, one row per time step and one numeric column per signal, plus a **binary "
                "failure/event column**. Pick the target and the levers you can control.")
    up = st.file_uploader("CSV file", type=["csv"])
    if up is not None:
        raw = pd.read_csv(up)
        num = raw.select_dtypes("number").dropna(axis=1, how="all")
        num = num.interpolate().ffill().bfill()
        st.dataframe(num.head(), hide_index=True)
        cols = list(num.columns)
        bin_cols = [c for c in cols if set(np.unique(num[c])) <= {0, 1}]
        tgt = st.selectbox("Failure / target column (0/1)", bin_cols or cols)
        levers = st.multiselect("Controllable levers", [c for c in cols if c != tgt])
        exo = st.multiselect("External drivers nothing can cause (optional)", [c for c in cols if c not in levers + [tgt]])
        if st.button("Discover causes and recommend", type="primary") and levers:
            d = num[cols].iloc[-8000:].reset_index(drop=True)
            with st.spinner("Causal discovery..."):
                cfg = DiscoveryConfig(target=tgt, exogenous=tuple(exo))
                g = discover(d, cfg)
                g = bootstrap_confidence(d, g, cfg, n_boot=5)
                tw = CausalTwin(g, target=tgt, n_members=3).fit(d)
                haz = tw.hazard_series(d)
                cand = np.where(haz > np.nanquantile(haz, 0.85))[0]
                cand = cand[cand > 5]
                st_ = np.random.default_rng(0).choice(cand, min(25, len(cand)), replace=False)
                rr = recommend(tw, tw.history_at(d, st_), {v: ("", 1.0, (-1, 1)) for v in levers},
                               target=0.3, n_samples=30)
            st.markdown("**Discovered causal edges**")
            st.dataframe(g.to_frame()[["cause", "effect", "lag", "r", "confidence"]].round(3), hide_index=True)
            st.markdown("**Causal ancestors of the target:** " + ", ".join(sorted(g.ancestors(tgt))) or "none")
            st.dataframe(pd.DataFrame(rr["levers"]), hide_index=True)
            if rr["plans"]:
                p = rr["plans"][0]
                st.success(f"Smallest plan: **{p.label()}**, predicted risk reduction {pct(p.reduction)} "
                           f"(90% CI {pct(p.ci[0])}–{pct(p.ci[1])}).")
            else:
                st.warning("No lever combination within ±25% reaches a 30% risk reduction.")
