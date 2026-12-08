# 🧬 CausalTwin: AI That Discovers *Why* a System Is Failing

**SNH'26 · Track 1 (Artificial Intelligence) · Problem 1: CausalTwin**

Most predictive-maintenance AI says *"82% failure probability"*. CausalTwin says:

> **Reducing spindle speed by 7.9% will cut failure risk from 49.1% to 26.8% (-45%, 90% CI 44-47%).**
> Mechanism: `spindle_speed → tool_temp → tool_stress → failure`.
> Changing **coolant flow** or the **cabinet fan** gives negligible improvement, even though both are strongly correlated with failure (r = +0.63). Neither has a causal path to failure.

We then **apply that advice to the real (simulated) plant**, and the actual risk falls by **51%**. With the twin running the machine for two days, failure events fall by **46–55%**.

📄 [Architecture diagram](docs/architecture.png)

### How CausalTwin addresses each judging criterion

| Criterion | Evidence |
|---|---|
| **Technical implementation (25%)** | PCMCI-style discovery re-implemented with nonlinear CI tests and stability selection; structural causal model with a bootstrap ensemble; do-interventions, counterfactuals and CUSUM drift monitoring; graph F1 0.97, effect r = 0.999; CI-tested, linted code |
| **Innovation and originality (20%)** | Monitoring the twin's *own physical equations* to detect silent mechanism changes; minimal-cost intervention search; counterfactual RCA; hidden-confounder alarm; active experiment designer |
| **Problem solving and impact (20%)** | Closed-loop test: 46–55% fewer failure events, ROI calculator in ₹; correlation advice shown to *triple* failures |
| **User experience (15%)** | 12-tab dashboard with a guided *Start here* story, plain-language narratives, what-if sliders, downloadable report and audit trace, CSV upload for your own data |
| **Scalability and feasibility (10%)** | 80 variables in 12 s, 160 in 64 s (F1 0.99), parallel discovery, REST API, Docker, CI; works on real hardware data (SKAB) and an industrial benchmark (TEP) |
| **Presentation and demonstration (10%)** | Guided dashboard story, architecture diagram, every number reproducible with two commands |

![architecture](docs/architecture.png)

---

## The problem

On factory floors and in cloud infrastructure, energy grids and logistics, dozens of signals move together. A conventional ML model learns which signals *co-occur* with failure. It cannot tell **"sensor X is correlated with failure"** apart from **"changing X would prevent failure."** Acting on correlations can fail or even make things worse. Our benchmark shows this directly: a correlation-driven fix **increased** failure risk by 45%.

**Target users:** maintenance and reliability engineers, process engineers, plant operators, and SRE/infra teams. They need to know *which knob to turn, by how much, and how sure we are*, not just that a failure is coming.

## The solution

CausalTwin is a **causal digital twin**. It learns a structural causal model of the system from heterogeneous data and keeps updating it as the system changes. It supports interventional *"what-if"* queries and recommends the **smallest, cheapest intervention** that prevents the failure. Each recommendation comes with a confidence score, refutation tests and an audit trail.

```
 sensor streams (mixed rates, packet loss, jitter) ─┐
 event log (batch changes, failures, maintenance)  ─┴─► 1. Ingestion & alignment
                                                          │
                     ┌────────────────────────────────────┘
                     ▼
 2. Causal discovery (PCMCI-style, nonlinear CI tests, FDR, bootstrap stability)
                     │   rolling windows ──► 7. Causal drift detection & re-learning
                     ▼
 3. Structural Causal Model (spline + interaction structural equations, 5-model ensemble)
                     │
      ┌──────────────┼────────────────────┬──────────────────────────┐
      ▼              ▼                    ▼                          ▼
 4. What-if     5. Minimal-intervention   6. Counterfactual       8. Confidence &
    simulator      recommender (cost-      root-cause analysis     explanation layer
    (do-calculus   aware, single + combo   (abduction-action-      (paths, CIs, placebo,
    Monte-Carlo)   plans, verified)        prediction)             split-half, JSON trace)
                     │
                     ▼
 9. Ground-truth oracle: every prediction checked against the true plant physics
```

## Key features

| Requirement in the problem statement | What CausalTwin does |
|---|---|
| Ingest heterogeneous time-series + event data | 10 sensor streams at different rates (1-min and 5-min) with 1.5% packet loss and timestamp jitter, plus an event log. All are aligned onto one grid with a data-quality report (`ingest.py`). |
| Discover causal relationships | Lagged **PCMCI-style** discovery: PC condition selection, then Momentary Conditional Independence tests using **nonlinear (spline) residualisation**, Benjamini-Hochberg FDR and effect-size floors, plus **stability selection** over bootstrap sub-windows. Time order orients every edge (`discovery.py`). |
| Separate correlation from intervention-based causality | MCI conditions on the parents of *both* cause and effect, which blocks confounding. The **placebo test** injects a fake sensor and a shuffled lever, and neither may be found causal. Side-by-side benchmark against correlation and predictive-ML advice. |
| Simulate what-if interventions | Learned SCM with **non-compounding shift interventions** ("hold X 7% below its natural trajectory") and hard `do(X=x)`. Monte-Carlo with **common random numbers** gives paired, low-variance comparisons, and a 5-member bootstrap ensemble captures model uncertainty (`twin.py`). |
| Predict downstream effect | Full trajectories of load → temperature → stress → failure risk over the next 20 minutes, with uncertainty bands. |
| Recommend the smallest intervention | Grid search over every lever and direction, interpolated minimal magnitude, **two-lever combination plans**, operational cost weights, a safety margin, and re-verification with fresh noise (`recommend.py`). |
| Confidence / explanation layer | Causal paths with per-edge strength, lag and bootstrap stability, a 90% CI, P(meets target), placebo and split-half refutations, a 0-100 **causal confidence score**, plain-English narrative and a downloadable JSON decision trace (`explain.py`). |
| Dynamic causal graph | **CUSUM drift monitor on every structural equation** detects mechanism changes within minutes, localises the broken equation and the change point, and rejects envelope excursions. The twin then **re-learns from post-change data only**. Rolling-window re-discovery tracks how each edge and lever effect evolves (`dynamic.py`). |
| Closed-loop impact | The twin controls the ground-truth plant for days on alert; failures, throughput and running cost are compared across 4 policies, with a monthly ROI in ₹ (`impact.py`). |
| Knows what it doesn't know | Per-lever model uncertainty from the ensemble. Proposes the smallest *safe* experiment (lever dithering) that would halve it, or says none is needed (`experiment.py`). |
| Demonstration dataset | A CNC milling-cell simulator with a **known** structural causal model, so every causal claim can be verified (`simulator.py`). The dashboard also has a **"Your data" tab** for running the engine on any CSV. |

### What makes it stand out
1. **Verified, not just plausible.** Every interventional prediction is checked against the true physics of the plant. Recommended plans are applied to the real system and the realised risk reduction is reported next to the prediction.
2. **Built-in causal traps.** Operators raise coolant and the cabinet fan on hot days, so both are *positively* correlated with failure. Coolant actually prevents failure, while the fan does nothing. Vibration is a symptom, and spindle speed is confounded by material hardness. CausalTwin handles each case correctly; correlation and predictive ML get them wrong.
3. **The system changes during the demo.** At minute 14,000 the coolant nozzle clogs and a spindle bearing wears, with **no log entry**. The twin detects the causal drift, re-learns the graph, and switches its advice from "reduce feed" to "reduce spindle speed."
4. **Minutes, not days, to notice the plant changed:** the twin watches its own equations and flags a mechanism change 13 minutes after it happens.
5. **Counterfactual root cause of individual failures.** "Would *this* failure have happened if ambient temperature had been typical?" The twin answers by recovering the exogenous noise (Pearl's abduction-action-prediction).

## Results (seed 7, reproducible with `python run_demo.py`)

| Metric | Before drift | After drift |
|---|---|---|
| Causal graph F1 vs ground truth | **0.97** | **0.92** |
| Correlation-graph baseline F1 | 0.31 (77 false edges) | 0.32 (66 false edges) |
| Predicted vs true lever effects | **r = 0.999, MAE 3.1 pp** | **r = 1.000, MAE 3.7 pp** |
| Direction of every material lever correct | ✅ 100% | ✅ 100% |
| Best lever identified correctly | ✅ feed_rate ↓ | ✅ spindle_speed ↓ |
| Cheapest plan meeting the 40% target | **coolant ↑19%** (cheap, counter-intuitive) | spindle ↓7.9% |
| Predicted → **actual** risk reduction | 45% → **46%** | 45% → **51%** |
| Plans meeting the target on the real plant | 5/5 | 4/4 |
| Placebo test | passed | passed |

**Causal drift (CUSUM on the twin's structural equations):** the alarm fires **13 minutes** after the hidden change. The change point is located **exactly** (minute 14,000) and the broken equation is identified (`tool_temp`, which is where the clogged nozzle and worn bearing act). The rolling-window method needed 4,000 minutes. There were **0 false alarms** over 24,000 minutes, and **0 false alarms in no-change control runs** on 3 seeds.

**Real effect of each method's advice (same 10% change):**

| Method | Before drift | After drift |
|---|---|---|
| Correlation analysis | spindle ↑ → risk **+58% (harmful)** | cabinet_fan ↓ → 0% |
| Predictive ML (gradient boosting, AUC 0.84-0.89) | cabinet_fan ↑ → 0% | feed ↓ → -34% |
| **CausalTwin** | **feed ↓ → -45%** | **spindle ↓ → -58%** |

**Robustness across independent plant histories (seeds 7 / 11 / 23):**

| | Seed 7 | Seed 11 | Seed 23 |
|---|---|---|---|
| Graph F1 (before / after drift) | 0.97 / 0.92 | 0.97 / 0.94 | 1.00 / 0.94 |
| Effect r (before / after) | 0.999 / 1.000 | 0.999 / 0.997 | 0.999 / 0.997 |
| Effect MAE, pp (before / after) | 3.1 / 3.7 | 1.7 / 4.7 | 2.6 / 5.6 |
| Best lever correct (both regimes) | ✅ | ✅ | ✅ |
| Top recommended plan met target on real plant | ✅ ✅ | ✅ ✅ | ✅ ✅ |
| Drift alarm delay / change-point error | 13 min / 0 | 12 min / 3 | 16 min / 1 |
| Correlation advice | harmful / useless | harmful / useless | harmful / useless |
| Predictive-ML advice | useless / ok | useless / useless | **harmful (+34%)** / ok |

### What improved in v2
| | v1 | v2 |
|---|---|---|
| Effect prediction error (MAE) | 10-12 pp, under-predicted | **3-4 pp, unbiased** (structural equations re-specified: interactions, less shrinkage) |
| Drift detection delay | 4,000 min (rolling windows) | **13 min** (CUSUM on equation residuals + persistence and envelope checks) |
| Graph F1 after drift | 0.87 | **0.92** (stability selection + learning from all post-change data) |
| Lever directions correct after drift | 80% | **100%** |

## Business impact: the twin in the loop (`impact.py`)

The ground-truth plant runs for 2 days, 24 independent futures, with identical disturbances under each policy:

| Policy | Before drift: failures/day | After drift: failures/day | Throughput lost (after) |
|---|---|---|---|
| No action | 134 | 169 | 0% |
| **CausalTwin plan, applied on alert** | **60 (-55%)** | **92 (-46%)** | 0.7% |
| CausalTwin plan, always on | 41 (-69%) | 26 (-85%) | 4.7% |
| Correlation advice, on alert | **393 (+195%)** | 169 (±0%) | 0% |

At ₹800 per failure event, 3 min downtime per event and ₹3,000 per machine-hour, the twin's plan is worth about **₹21–40 lakh per machine per month**. The dashboard recomputes this for your prices and picks the most profitable policy.

## Scalability (`benchmarks/scaling.py`)

| Variables | 10 | 20 | 40 | 80 | 160 |
|---|---|---|---|---|---|
| Discovery time (2 CPU cores) | 0.2 s | 0.7 s | 3.0 s | 11.8 s | 64.4 s |
| Graph F1 | 1.00 | 1.00 | 0.99 | 0.99 | 0.99 |

Random nonlinear lagged systems with 4,000 time steps. Discovery runs in parallel over target variables, and cost grows roughly with the square of the number of variables.

## Real-world validation (beyond our simulator)

The same engine, unchanged, on two public benchmarks we didn't build. Results are reported as they came out (`python run_benchmarks.py`).

**SKAB: real pump-testbed hardware** (34 runs; valve closures, leaks, rotor imbalance, cavitation, hot water; official leaderboard protocol: learn from the first 400 s, score the rest)

| Method | F1 | FAR % | MAR % |
|---|---|---|---|
| Conv-AE (deep) | 0.78 | 13.6 | 28.0 |
| MSET | 0.78 | 39.7 | 14.1 |
| **CausalTwin (equation-residual detector)** | **0.77** | 49.6 | **9.9** |
| T-squared+Q (PCA) | 0.76 | 26.6 | 24.9 |
| LSTM-AE | 0.74 | 30.0 | 25.9 |
| Isolation forest | 0.29 | 2.6 | 82.9 |

- On par with the best published detectors and with the lowest missed-alarm rate, using no deep learning. The weakness is a high false-alarm rate.
- **Which sensor first broke physics:** the physically expected sensor ranks 1st in 18/30 runs and in the top 3 in 27/30. A raw-deviation baseline is equal on top-1 (18/30) and better on top-3 (30/30).

**Tennessee Eastman Process: industrial standard** (52 variables, closed-loop chemical plant, 9 faults with a documented physical location)

- The causal graph and 52 structural equations are learned from normal data in about 5 s on a laptop CPU.
- **Root cause ranked 1st: 5/9 faults, top-3: 6/9.** This ties PCA contribution plots, the classic industrial RCA method (5/9, 6/9), and the twin also gives the causal path behind each answer.
- Detection is weaker than PCA's statistic here (mean detection rate 0.42 vs 0.74). Use the twin for *why*, and any detector for *when*.

**Stress tests: breaking the assumptions on purpose** (`python -m causaltwin.benchmarks.stress`)

| Scenario | Graph F1 | Effect r | Effect error | Best lever right | Hidden-confounder alarm |
|---|---|---|---|---|---|
| Baseline | 0.94 | 0.999 | 3.0 pp | ✅ | none (correct) |
| +10% sensor noise | 0.92 | 0.999 | 3.1 pp | ✅ | 2 pairs (measurement error) |
| Tool-stress sensor missing | 0.86 | 0.990 | 3.8 pp | ✅ | none |
| **Hidden confounder** (ambient temp removed) | 0.77 | 0.953 | 10.1 pp | ✅ | **fires on fan ↔ tool_temp** |
| Only 2,000 minutes of data | 0.81 | 0.773 | 21.3 pp | ✅ | none |
| **Hidden persistent driver** (hardness removed) | 0.81 | 0.734 | 18.9 pp | ❌ | **misses it** |

## Known gaps and how they are handled

| Gap | Status |
|---|---|
| Validated only on simulated data | **Covered:** SKAB (real hardware) and Tennessee Eastman (industry standard) benchmarks |
| Unmeasured confounders break causal claims | **Partly covered:** a residual-correlation alarm lowers confidence for affected plans. It catches confounders with fast variation, but **not** slowly varying hidden drivers (stress test). Mitigation: log such drivers as events (as done here for material hardness). |
| Effects within one sampling interval (contemporaneous) | **Open:** the discovery engine is lag-based, so very fast loops (e.g. TEP pressures at 3-min sampling) look like noise. A PCMCI+-style contemporaneous step is the next upgrade. |
| Small data | Effect sizes degrade at about 1.4 days of 1-min data (21 pp error), though the best lever is still found. CIs and the split-half check expose this. |
| False alarms on real hardware | SKAB false-alarm rate is high (50%). Threshold tuning per site is required in deployment. |
| Interventions validated only in simulation | **Partly covered:** closed-loop control validated against the ground-truth plant over days. A live A/B test on real equipment is still open (the API's `/whatif` + `/monitor` support this loop). |
| Deployment / scalability | **Covered:** REST API (FastAPI), Dockerfile, fast mode for small machines, parallel discovery (80 variables in 12 s), GitHub Actions CI. |
| Not enough independent variation in history | **Covered as decision support:** the experiment designer quantifies per-lever uncertainty and proposes a safe dithering test. In simulated validation (6 small-data cases, `run_benchmarks.py`) the designed experiment beat passive data collection in 2, was worse in 1 and made no difference in 3, so we don't claim a general gain. |

![baselines](artifacts/fig_baselines.png)
![pred vs true](artifacts/fig_pred_vs_true.png)
![drift](artifacts/fig_drift.png)

## Run it

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run_demo.py          # full pipeline (~3 min) -> artifacts/ (report, figures, cache)
streamlit run app.py        # dashboard at http://localhost:8501
python -m pytest -q         # 5 end-to-end tests incl. the API (~15 s); CI runs them on every push

# real-world benchmarks (downloads TEP + SKAB from GitHub, ~20 MB)
python -m causaltwin.benchmarks.fetch
python run_benchmarks.py    # ~5 min -> artifacts/benchmarks.json, shown in the "Real-world benchmarks" tab

# REST API (interactive docs at http://localhost:8000/docs)
uvicorn api:app --port 8000

# Docker
docker build -t causaltwin . && docker run -p 8501:8501 causaltwin
```

To try the **Your data** tab, upload `sample_data.csv` (a wide 8,000-row export), choose `failure` as the target, and pick any levers.

The dashboard starts instantly when `artifacts/pipeline.pkl` exists. Otherwise it runs the pipeline once on first load.

**Dashboard tabs:** Start here · Recommendation · Business impact · Causal graph (with ground-truth overlay and time slider) · What-if simulator (sliders, twin vs real plant vs predictive-ML) · Correlation vs causation · Incident root cause · Causal drift · Plant data · Validation & audit (JSON trace download) · Real-world benchmarks · Your data (upload a CSV).

**API endpoints:** `GET /health`, `GET /graph`, `POST /whatif` (`{"actions": {"spindle_speed": -0.07}}`), `POST /recommend` (`{"target": 0.4}`), `POST /monitor` (stream rows in; get the drift alarm and the broken equation), `GET /trace`.

**Deploy:** push to GitHub, then go to share.streamlit.io and pick `app.py`. Without a cached `artifacts/pipeline.pkl`, the app builds the twin on first load in fast mode (about 1-2 min). Commit the pickle for an instant start.

## Project structure

```
causaltwin/
  simulator.py   ground-truth plant SCM, heterogeneous sensors/events, intervention oracle
  ingest.py      align multi-rate streams + event log onto one grid
  discovery.py   PCMCI-style lagged discovery, spline CI tests, FDR, bootstrap stability
  twin.py        learned SCM, Monte-Carlo interventions, counterfactuals
  recommend.py   minimal-cost intervention search (single + combination plans)
  explain.py     causal paths, placebo refutation, confidence score, narrative
  baselines.py   correlation and predictive-ML (gradient boosting) baselines
  dynamic.py     rolling re-discovery, causal drift alerts
  pipeline.py    end-to-end orchestration + ground-truth validation + incident RCA
  impact.py      closed-loop control test + monthly ROI
  experiment.py  active experiment designer (+ validation against passive data)
  benchmarks/    fetch.py (TEP + SKAB download), tep.py, skab.py, stress.py, scaling.py
app.py           Streamlit dashboard
api.py           FastAPI REST service
run_demo.py      CLI: runs everything, writes artifacts/ (results.json, report.md, figures)
run_benchmarks.py  real-world + stress benchmarks -> artifacts/benchmarks.json
Dockerfile       container (dashboard on 8501, API on 8000)
tests/           end-to-end + API tests
docs/            architecture diagram (+ script that draws it)
.github/         CI workflow (lint + tests)
pyproject.toml   package metadata, lint config
```

## Technology stack
Python 3.10+, NumPy, pandas, SciPy, scikit-learn (spline transformers, Ridge/logistic structural equations, gradient-boosting and PCA baselines), Streamlit and Plotly (dashboard), joblib (parallel discovery), FastAPI (REST API), Docker, GitHub Actions CI, Ruff, Matplotlib (report figures), pytest.

## Third-party technologies and AI disclosure
- **Libraries:** NumPy, pandas, SciPy, scikit-learn, Streamlit, Plotly, FastAPI, Uvicorn, Matplotlib, pytest (all open source).
- **Methods:** the discovery algorithm follows the published PCMCI approach (Runge et al., 2019, *Science Advances*). It is **re-implemented from scratch** here with spline-based conditional independence tests, not imported from a package. The counterfactual procedure follows Pearl's abduction-action-prediction framework.
- **Models/APIs:** no external AI models or paid APIs are used at runtime. Every model is trained locally on the data.
- **Datasets:** (1) synthetic data from our own simulator, so ground truth is known; (2) **Tennessee Eastman Process** data (Braatz group, University of Illinois; Downs & Vogel 1993), from github.com/camaramm/tennessee-eastman-profBraatz; (3) **SKAB, Skoltech Anomaly Benchmark** (Katser & Kozitsin, 2020, GPL-3.0), from github.com/waico/SKAB, with its published leaderboard numbers quoted for comparison. Both are downloaded by `causaltwin/benchmarks/fetch.py`, not redistributed.
- **AI-assisted development:** an AI coding assistant (Claude) was used to help write and debug the code. The team reviewed and understands the full implementation.

## Next steps
- A contemporaneous-effects discovery step (PCMCI+) for fast control loops.
- Connectors for OPC-UA/MQTT and Prometheus streams on top of `/monitor`.
- A closed-loop A/B validation of recommendations on live equipment.
