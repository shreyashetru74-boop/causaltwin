"""
Heterogeneous data ingestion.

Input:  long-format sensor streams (timestamp, sensor, value) sampled at
        different rates with jitter and packet loss, plus an event log
        (timestamp, event, payload).
Output: one aligned, gap-filled, regularly sampled frame the causal engine
        can work with, and a data-quality report.

Works for any plant: pass your own CSVs with the same long format.
"""
from __future__ import annotations

import pandas as pd


def align_streams(sensors: pd.DataFrame, events: pd.DataFrame | None = None,
                  freq: str = "1min", max_gap: int = 10) -> tuple[pd.DataFrame, dict]:
    sensors = sensors.copy()
    sensors["timestamp"] = pd.to_datetime(sensors["timestamp"])
    start = sensors["timestamp"].min().round(freq)
    end = sensors["timestamp"].max().round(freq)
    grid = pd.date_range(start, end, freq=freq)

    report = {"sensors": {}}
    cols = {}
    for name, g in sensors.groupby("sensor"):
        s = g.set_index("timestamp")["value"].sort_index()
        # snap jittered timestamps to the nearest grid slot, average duplicates
        s.index = s.index.round(freq)
        s = s.groupby(level=0).mean().reindex(grid)
        coverage = float(s.notna().mean())
        s = s.interpolate(method="linear", limit=max_gap, limit_area="inside")
        s = s.ffill().bfill()
        cols[name] = s
        report["sensors"][name] = {"raw_coverage": round(coverage, 4),
                                   "median_interval_s": float(g["timestamp"].sort_values()
                                                              .diff().dt.total_seconds().median())}
    df = pd.DataFrame(cols, index=grid)

    if events is not None and len(events):
        ev = events.copy()
        ev["timestamp"] = pd.to_datetime(ev["timestamp"]).dt.round(freq)
        # batch changes -> material hardness state variable
        bc = ev[ev["event"] == "batch_change"]
        if len(bc):
            vals = bc["payload"].str.extract(r"hardness=([0-9.]+)")[0].astype(float)
            hs = pd.Series(vals.values, index=bc["timestamp"]).groupby(level=0).last()
            df["material_hardness"] = hs.reindex(grid).ffill().bfill()
        # failures -> binary target
        fl = ev[ev["event"] == "tool_failure"]
        df["failure"] = 0.0
        df.loc[df.index.isin(fl["timestamp"]), "failure"] = 1.0
        report["events"] = ev["event"].value_counts().to_dict()
    df.index.name = "timestamp"
    report["rows"] = len(df)
    return df, report
