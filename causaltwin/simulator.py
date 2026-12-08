"""
Ground-truth plant simulator: a CNC milling cell described by a known
Structural Causal Model (SCM).

Why a simulator? Causal claims can only be *verified* when the true causal
mechanism is known. The simulator gives us:
  * realistic heterogeneous data (sensor streams at different rates, packet
    loss, and an event log) for the twin to learn from, and
  * an oracle: we can apply the *same* intervention to the real system and
    measure the true effect, so every prediction the twin makes is checkable.

Causal traps built in on purpose:
  * Confounding: operators raise coolant flow and the cabinet fan when the
    workshop is hot. Coolant is therefore *positively* correlated with failure
    even though it causally *prevents* failure.
  * Pure spurious correlate: the cabinet fan has no effect on the tool at all,
    yet it is strongly correlated with failure.
  * Symptoms: vibration and power draw are effects of stress/load. They are
    excellent predictors but useless levers.
  * Regime change: at `regime_change_at` the coolant nozzle clogs (coolant
    effect drops by ~80%) and a worn spindle bearing makes spindle speed heat
    the tool. The best intervention changes - the twin must notice.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

VARIABLES = [
    "ambient_temp",      # exogenous, deg C
    "material_hardness", # exogenous (event driven), HRC
    "spindle_speed",     # actionable, rpm
    "feed_rate",         # actionable, mm/min
    "coolant_flow",      # actionable, L/min
    "cabinet_fan",       # actionable, % duty
    "motor_load",        # internal, %
    "tool_temp",         # internal, deg C
    "tool_stress",       # internal, wear/stress index
    "vibration",         # symptom, mm/s
    "power_draw",        # symptom, kW
    "failure",           # target, 0/1 tool breakage
]

ACTIONABLE = {
    # name: (unit, cost weight per % change, allowed directions)
    "spindle_speed": ("rpm", 3.0, (-1, +1)),
    "feed_rate": ("mm/min", 2.5, (-1, +1)),
    "coolant_flow": ("L/min", 1.0, (-1, +1)),
    "cabinet_fan": ("% duty", 0.5, (-1, +1)),
}

TARGET = "failure"


def true_graph(regime: int = 1) -> set[tuple[str, str]]:
    """Ground-truth summary graph (cause -> effect), self-loops excluded."""
    edges = {
        ("ambient_temp", "coolant_flow"),
        ("ambient_temp", "cabinet_fan"),
        ("ambient_temp", "tool_temp"),
        ("material_hardness", "spindle_speed"),
        ("material_hardness", "feed_rate"),
        ("material_hardness", "motor_load"),
        ("spindle_speed", "motor_load"),
        ("spindle_speed", "vibration"),
        ("feed_rate", "motor_load"),
        ("coolant_flow", "tool_temp"),
        ("motor_load", "tool_temp"),
        ("motor_load", "tool_stress"),
        ("motor_load", "power_draw"),
        ("tool_temp", "tool_stress"),
        ("tool_temp", "failure"),
        ("tool_stress", "vibration"),
        ("tool_stress", "failure"),
    }
    if regime == 2:
        edges.add(("spindle_speed", "tool_temp"))
        # coolant -> tool_temp still exists, only much weaker
    return edges


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _relu(x):
    return np.maximum(x, 0.0)


@dataclass
class PlantParams:
    coolant_gain: float = 1.1        # deg C removed per L/min (regime 1)
    coolant_gain_r2: float = 0.22    # after nozzle clog
    bearing_heat_r2: float = 0.02    # deg C per rpm above 3200 (regime 2 only)
    fail_intercept: float = -6.6
    batch_every: float = 300.0
    regime_change_at: int | None = 14000
    ambient_every: int = 5           # slow ambient probe (minutes)


@dataclass
class PlantSimulator:
    """Vectorised SCM. A 'state' is a dict var -> np.ndarray (one entry per
    parallel world), plus the latent AR noise of ambient temperature."""

    params: PlantParams = field(default_factory=PlantParams)
    seed: int = 7

    # ----------------------------------------------------------- mechanisms
    def regime(self, t: int) -> int:
        rc = self.params.regime_change_at
        return 2 if (rc is not None and t >= rc) else 1

    def step(self, prev: dict, t: int, rng: np.random.Generator,
             shift: dict | None = None, noise: dict | None = None) -> dict:
        """One time step. `shift` = {var: relative change}: the variable is
        held delta% away from the value it would naturally have taken,
        X_t := X_t^natural * (1 + delta)  (no compounding through its own lag).
        `noise` lets callers inject common random numbers."""
        p = self.params
        n = len(prev["tool_temp"])
        shift = shift or {}
        z = noise if noise is not None else self.draw_noise(rng, n)
        reg = self.regime(t)
        new = {}

        def do(name, value):
            if name in shift:
                # remember the natural (pre-intervention) value so the shift
                # is an offset from the natural trajectory, not compounding
                new["_nat_" + name] = value
                value = value * (1.0 + shift[name])
            new[name] = value

        def own(name):
            return prev.get("_nat_" + name, prev[name]) if name in shift else prev[name]

        # exogenous environment
        amb_e = 0.98 * prev["_amb_e"] + 0.35 * z["amb"]
        new["_amb_e"] = amb_e
        do("ambient_temp", 25.0 + 6.0 * np.sin(2 * np.pi * t / 1440.0) + amb_e)
        hard = np.where(z["batch_u"] < 1.0 / p.batch_every,
                        z["batch_val"], prev["material_hardness"])
        do("material_hardness", hard)

        H, A = prev["material_hardness"], prev["ambient_temp"]
        # operator policies (confounded by hardness / ambient)
        do("spindle_speed", 0.9 * own("spindle_speed")
           + 0.1 * (3200.0 - 20.0 * (H - 55.0)) + 40.0 * z["s"])
        do("feed_rate", 0.9 * own("feed_rate")
           + 0.1 * (400.0 - 4.0 * (H - 55.0)) + 10.0 * z["f"])
        do("coolant_flow", 0.9 * own("coolant_flow")
           + 0.1 * (20.0 + 0.8 * (A - 25.0)) + 0.3 * z["c"])
        do("cabinet_fan", np.clip(0.9 * own("cabinet_fan")
           + 0.1 * (50.0 + 5.0 * (A - 25.0)) + 1.0 * z["k"], 0.0, 100.0))

        S, F, C = prev["spindle_speed"], prev["feed_rate"], prev["coolant_flow"]
        L, T, W = prev["motor_load"], prev["tool_temp"], prev["tool_stress"]

        load = 45.0 * (np.clip(S, 1, None) / 3000.0) ** 0.6 \
            * (np.clip(F, 1, None) / 400.0) ** 0.8 \
            * (np.clip(H, 1, None) / 55.0) ** 1.2
        do("motor_load", load + 1.5 * z["l"])

        cg = p.coolant_gain if reg == 1 else p.coolant_gain_r2
        t_eq = 11.0 + 0.9 * L + 1.5 * (A - 25.0) - cg * (C - 20.0)
        if reg == 2:
            t_eq = t_eq + p.bearing_heat_r2 * (S - 3200.0)
        do("tool_temp", 0.7 * own("tool_temp") + 0.3 * t_eq + 1.0 * z["t"])

        w_eq = 0.5 * _relu(T - 45.0) + 0.15 * _relu(L - 40.0)
        do("tool_stress", 0.8 * own("tool_stress") + 0.2 * w_eq + 0.3 * z["w"])
        do("vibration", 0.5 + 0.0003 * S + 0.35 * W + 0.25 * z["v"])
        do("power_draw", 2.0 + 0.12 * L + 0.3 * z["p"])

        prob = self.failure_prob(prev)
        new["_p_fail"] = prob
        new["failure"] = (z["fail_u"] < prob).astype(float)
        return new

    def failure_prob(self, prev: dict) -> np.ndarray:
        p = self.params
        return _sigmoid(p.fail_intercept + 0.6 * prev["tool_stress"]
                        + 0.08 * _relu(prev["tool_temp"] - 55.0))

    @staticmethod
    def draw_noise(rng: np.random.Generator, n: int) -> dict:
        keys = ["amb", "s", "f", "c", "k", "l", "t", "w", "v", "p"]
        z = {k: rng.standard_normal(n) for k in keys}
        z["batch_u"] = rng.random(n)
        z["batch_val"] = rng.uniform(40.0, 70.0, n)
        z["fail_u"] = rng.random(n)
        return z

    def initial_state(self, n: int = 1) -> dict:
        init = {
            "_amb_e": 0.0, "ambient_temp": 25.0, "material_hardness": 55.0,
            "spindle_speed": 3200.0, "feed_rate": 400.0, "coolant_flow": 20.0,
            "cabinet_fan": 50.0, "motor_load": 47.0, "tool_temp": 52.0,
            "tool_stress": 3.0, "vibration": 2.5, "power_draw": 7.6,
            "failure": 0.0, "_p_fail": 0.0,
        }
        return {k: np.full(n, v, dtype=float) for k, v in init.items()}

    # ------------------------------------------------------------ simulate
    def simulate(self, n_steps: int = 24000, burn_in: int = 500):
        """Returns (clean ground-truth frame incl. latent state, sensor
        streams with heterogeneous sampling, event log)."""
        rng = np.random.default_rng(self.seed)
        state = self.initial_state(1)
        rows = []
        for t in range(-burn_in, n_steps):
            state = self.step(state, max(t, 0), rng)
            if t >= 0:
                rows.append({k: float(v[0]) for k, v in state.items()})
        truth = pd.DataFrame(rows)
        truth.index.name = "t"
        sensors, events = self._observe(truth, rng)
        return truth, sensors, events

    def _observe(self, truth: pd.DataFrame, rng: np.random.Generator):
        """Turn the clean state into messy, heterogeneous observations."""
        n = len(truth)
        base = pd.Timestamp("2026-11-20 00:00:00")
        streams = []
        fast = ["spindle_speed", "feed_rate", "coolant_flow", "cabinet_fan",
                "motor_load", "tool_temp", "tool_stress", "vibration", "power_draw"]
        for var in fast:
            keep = rng.random(n) > 0.015          # 1.5% packet loss
            idx = np.where(keep)[0]
            jitter = rng.uniform(-8, 8, len(idx))  # timestamp jitter (s)
            streams.append(pd.DataFrame({
                "timestamp": base + pd.to_timedelta(idx * 60 + jitter, unit="s"),
                "sensor": var, "value": truth[var].values[idx]}))
        # ambient probe is slow: one reading every few minutes
        idx = np.arange(0, n, self.params.ambient_every)
        streams.append(pd.DataFrame({
            "timestamp": base + pd.to_timedelta(idx * 60, unit="s"),
            "sensor": "ambient_temp", "value": truth["ambient_temp"].values[idx]}))
        sensors = pd.concat(streams).sort_values("timestamp").reset_index(drop=True)

        ev = []
        h = truth["material_hardness"].values
        for t in np.where(np.diff(h, prepend=np.nan) != 0)[0]:
            ev.append((base + pd.Timedelta(minutes=int(t)), "batch_change",
                       f"hardness={h[t]:.2f}"))
        for t in np.where(truth["failure"].values > 0)[0]:
            ev.append((base + pd.Timedelta(minutes=int(t)), "tool_failure", ""))
        rc = self.params.regime_change_at
        if rc is not None and rc < n:
            ev.append((base + pd.Timedelta(minutes=int(rc)), "maintenance_note",
                       "coolant nozzle partially blocked (unlogged root cause)"))
        events = pd.DataFrame(ev, columns=["timestamp", "event", "payload"])
        events = events.sort_values("timestamp").reset_index(drop=True)
        return sensors, events

    # -------------------------------------------------- oracle interventions
    def true_intervention_risk(self, truth: pd.DataFrame, t0_list, shifts: list[dict],
                               horizon: int = 20, n_worlds: int = 200,
                               seed: int = 123, metric: str = "mean_hazard") -> np.ndarray:
        """Ground-truth failure risk for each start time x each shift
        scenario, using common random numbers. metric as in CausalTwin.
        Returns array [len(t0_list), len(shifts)]."""
        out = np.zeros((len(t0_list), len(shifts)))
        for i, t0 in enumerate(t0_list):
            row = truth.iloc[t0]
            for j, sh in enumerate(shifts):
                rng = np.random.default_rng(seed + i)  # same noise per scenario
                state = {k: np.full(n_worlds, float(row[k])) for k in truth.columns}
                surv = np.ones(n_worlds)
                haz = np.zeros(n_worlds)
                for h in range(1, horizon + 1):
                    state = self.step(state, t0 + h, rng, shift=sh)
                    surv *= 1.0 - state["_p_fail"]
                    haz += state["_p_fail"]
                r = haz / horizon if metric == "mean_hazard" else 1.0 - surv
                out[i, j] = float(np.mean(r))
        return out
