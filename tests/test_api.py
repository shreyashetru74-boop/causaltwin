"""API smoke test (uses artifacts/pipeline.pkl if present, else builds a fast twin)."""
from fastapi.testclient import TestClient

import api


def test_api_endpoints():
    c = TestClient(api.app)
    assert c.get("/health").json()["status"] == "ok"
    assert len(c.get("/graph").json()) > 5
    r = c.post("/whatif", json={"actions": {"cabinet_fan": 0.1}}).json()
    assert abs(r["relative_reduction"]) < 0.05           # the fan is a red herring
    w = api.state()["window"]
    rows = w.iloc[:200].to_dict("records")
    m = c.post("/monitor", json={"rows": rows}).json()
    assert m["drift_alarm"] is False                      # normal data -> no alarm
    hot = w.iloc[:200].copy()
    hot["tool_temp"] = hot["tool_temp"] + 4.0             # tool runs hotter than its physics allow
    m2 = c.post("/monitor", json={"rows": hot.to_dict("records")}).json()
    assert m2["drift_alarm"] is True and "tool_temp" in m2["broken_equations"]
