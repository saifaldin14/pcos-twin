from fastapi.testclient import TestClient

from pcos_twin.api.main import app


def test_api_health_params_and_short_simulation(tmp_path, monkeypatch):
    monkeypatch.setenv("PCOS_TWIN_JOBS", str(tmp_path / "jobs.sqlite"))
    with TestClient(app) as client:
        assert client.get("/api/health").json()["status"] == "ok"
        names = {p["name"] for p in client.get("/api/params").json()["parameters"]}
        assert {"fb_gain", "S_I", "theca_activity"} <= names
        assert client.post("/api/simulate", json={"preset": "healthy", "overrides": {"nope": 1}}).status_code == 422
        r = client.post("/api/simulate", json={"preset": "healthy", "days": 60, "burn_in": 60, "points_per_day": 1})
        assert r.status_code == 200
        body = r.json()
        assert len(body["t"]) == 61 and "LH" in body["series"]
        rep = client.post("/api/report", json={"kind": "simulation", "payload": body, "provider": "none"}).json()
        assert rep["template"] and rep["narrative"] is None
