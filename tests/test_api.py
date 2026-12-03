"""Small functional test suite to accompany Week 2 / Class 8."""
from fastapi.testclient import TestClient
from app.main import app

VALID = {
    "pm25_today": 65.0,
    "temperature_c": 27.0,
    "humidity_pct": 58.0,
    "wind_kmh": 10.0,
    "region": "North",
}


def test_healthy():
    with TestClient(app) as client:
        r = client.get("/health")
        assert r.status_code == 200
        assert r.json()["model_loaded"] is True


def test_prediction():
    with TestClient(app) as client:
        r = client.post("/predict", json=VALID)
        assert r.status_code == 200
        assert r.json()["label"] in {"High risk", "Normal risk"}
        assert 0 <= r.json()["risk_probability"] <= 1


def test_missing_field():
    with TestClient(app) as client:
        body = {k: v for k, v in VALID.items() if k != "humidity_pct"}
        assert client.post("/predict", json=body).status_code == 422


def test_invalid_humidity():
    with TestClient(app) as client:
        assert client.post("/predict", json={**VALID, "humidity_pct": 130}).status_code == 422


def test_unknown_field_is_rejected():
    with TestClient(app) as client:
        assert client.post("/predict", json={**VALID, "patient_name": "Not needed"}).status_code == 422
