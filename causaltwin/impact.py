"""
Closed-loop impact evaluation: let the twin actually run the machine.

The twin watches the plant minute by minute. Whenever its own failure
hazard crosses the alert threshold it applies its recommended plan for
`hold` minutes, then releases. We run the *ground-truth* plant for days with
and without the twin in the loop (same random numbers, so the only
difference is the twin's actions) and count real tool failures, time spent
intervening and throughput lost.

Policies compared
  * no action            - today's practice
  * CausalTwin on alert  - recommended plan only when the twin raises an alert
  * plan always on       - same plan applied permanently (safe but costly)
  * correlation advice   - what a correlation dashboard would do on alert
"""
from __future__ import annotations

import numpy as np

# throughput elasticity: % production lost per % change of each lever
# (material removal rate ~ feed; spindle speed also limits cutting speed)
ELASTICITY = {"feed_rate": 1.0, "spindle_speed": 0.6, "coolant_flow": 0.0, "cabinet_fan": 0.0}
# running cost (currency per machine-hour) per 1% increase of a utility lever
OPEX_PER_PCT_HOUR = {"coolant_flow": 2.0, "cabinet_fan": 0.3}


def _twin_hazard(twin, hist: np.ndarray) -> np.ndarray:
    """hist: [worlds, tau_max, vars] -> one-step failure probability."""
    mech = twin.members[0][twin.target]
    tm = hist.shape[1]
    D = np.column_stack([hist[:, tm - l, twin.idx[p]] for p, l in mech.inputs])
    return mech.predict(D)


def run_policy(sim, truth, twin, t0: int, minutes: int, plan: dict | None, mode: str,
               threshold: float, hold: int = 20, n_worlds: int = 24, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    row = truth.iloc[t0]
    state = {k: np.full(n_worlds, float(row[k])) for k in truth.columns}
    prev = {k: np.full(n_worlds, float(truth.iloc[t0 - 1][k])) for k in truth.columns}
    V = twin.variables
    active = np.zeros(n_worlds, dtype=int)            # minutes of plan remaining
    failures = np.zeros(n_worlds)
    on_minutes = np.zeros(n_worlds)
    lost = np.zeros(n_worlds)
    opex = np.zeros(n_worlds)
    alerts = np.zeros(n_worlds)
    for h in range(1, minutes + 1):
        hist = np.stack([np.column_stack([prev[v] for v in V]), np.column_stack([state[v] for v in V])], axis=1)
        if plan and mode != "never":
            if mode == "always":
                active[:] = 1
            else:
                haz = _twin_hazard(twin, hist)
                trig = (haz > threshold) & (active == 0)
                alerts += trig
                active = np.where(trig, hold, active)
        on = active > 0
        shift = {v: np.where(on, d, 0.0) for v, d in (plan or {}).items()}
        prev = state
        state = sim.step(state, t0 + h, rng, shift=shift)
        failures += state["failure"]
        on_minutes += on
        lost += on * sum(ELASTICITY.get(v, 0.0) * abs(d) for v, d in (plan or {}).items())
        opex += on * sum(OPEX_PER_PCT_HOUR.get(v, 0.0) * max(d, 0) * 100 / 60 for v, d in (plan or {}).items())
        active = np.maximum(active - 1, 0)
    days = minutes / 1440
    return {"failures_per_day": float(failures.mean() / days),
            "failures_per_day_ci": [float(np.percentile(failures / days, 10)), float(np.percentile(failures / days, 90))],
            "time_intervening": float(on_minutes.mean() / minutes),
            "throughput_lost": float(lost.mean() / minutes),
            "alerts_per_day": float(alerts.mean() / days),
            "opex_per_day": float(opex.mean() / days)}


def closed_loop(sim, truth, R: dict, corr_choice: str, minutes: int = 2880, n_worlds: int = 24,
                seed: int = 11) -> dict:
    """R = analyse_window() result. Starts at the end of R's window."""
    twin, best = R["twin"], (R["plans"][0] if R["plans"] else None)
    if best is None:
        return {}
    haz = R["hazard"]
    threshold = float(np.nanquantile(haz, 0.85))       # the same alert level the twin uses
    t0 = max(R["start"] + 10, R["end"] - minutes - 2)   # same plant regime the twin learned
    plan = best["actions"]
    lever, sign = corr_choice[:-1], (1 if corr_choice[-1] == "+" else -1)
    corr_plan = {lever: sign * max(abs(d) for d in plan.values())}
    out = {"start_minute": int(t0), "days": minutes / 1440, "worlds": n_worlds,
           "alert_threshold": threshold, "plan": plan, "correlation_plan": corr_plan}
    for name, p, mode in [("no action", None, "never"), ("CausalTwin on alert", plan, "alert"),
                          ("plan always on", plan, "always"), ("correlation advice on alert", corr_plan, "alert")]:
        out[name] = run_policy(sim, truth, twin, t0, minutes, p, mode, threshold, n_worlds=n_worlds, seed=seed)
    base = out["no action"]["failures_per_day"]
    for k in ("CausalTwin on alert", "plan always on", "correlation advice on alert"):
        out[k]["failure_reduction"] = float(1 - out[k]["failures_per_day"] / max(base, 1e-9))
    return out


def money(cl: dict, cost_per_failure: float, downtime_min: float, value_per_hour: float,
          shifts_per_day: float = 24.0) -> dict:
    """Monthly economics (30 days) of each policy relative to doing nothing.
    A 'failure' is one tool-edge failure / scrapped-part event.
    cost_per_failure: tool insert + scrap; downtime_min: minutes the machine
    stands per event; value_per_hour: production value of one machine-hour."""
    base = cl["no action"]
    hours = shifts_per_day * 30
    out = {}
    for k in ("CausalTwin on alert", "plan always on", "correlation advice on alert"):
        p = cl[k]
        avoided = (base["failures_per_day"] - p["failures_per_day"]) * 30
        saved = avoided * (cost_per_failure + downtime_min / 60 * value_per_hour)
        throughput_cost = p["throughput_lost"] * hours * value_per_hour
        opex = p.get("opex_per_day", 0.0) * 30
        out[k] = {"failures_avoided": avoided, "failure_savings": saved,
                  "throughput_cost": throughput_cost, "running_cost": opex,
                  "net": saved - throughput_cost - opex}
    best = max(out, key=lambda k: out[k]["net"])
    out["best_policy"] = best if out[best]["net"] > 0 else "no action"
    return out
