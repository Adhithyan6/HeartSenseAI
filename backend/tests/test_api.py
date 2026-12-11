import pytest
from fastapi.testclient import TestClient

from app.main import app

BASE = {"age": 55, "sex": "male", "height_cm": 172, "weight_kg": 88,
        "smoker": True, "alcohol": False, "physically_active": False}
FULL = {**BASE, "sbp": 150, "dbp": 95, "total_cholesterol": 245, "hdl_cholesterol": 40,
        "fasting_glucose": 110}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert set(r.json()["models"]) == {"full", "no_labs", "no_bp", "profile_only"}


@pytest.mark.parametrize("extra,feature_set", [
    ({}, "profile_only"),
    ({"sbp": 130, "dbp": 85}, "no_labs"),
    ({"total_cholesterol": 210, "fasting_glucose": 95}, "no_bp"),
    ({"total_cholesterol": 210, "hba1c": 6.8}, "no_bp"),
    ({"sbp": 130, "dbp": 85, "total_cholesterol": 210, "diabetes": False}, "full"),
])
def test_feature_set_selection(client, extra, feature_set):
    r = client.post("/predict", json={**BASE, **extra})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["feature_set"] == feature_set
    assert 0 <= body["risk_probability"] <= 1
    assert body["category"] in {"Low", "Borderline", "Intermediate", "High"}
    assert "not a diagnostic device" in body["disclaimer"]


def test_full_profile_has_drivers_and_prevent(client):
    body = client.post("/predict", json=FULL).json()
    factors = [d["factor"] for d in body["top_drivers"]]
    assert "Blood pressure" in factors
    assert all(d["direction"] == "raises" for d in body["top_drivers"])
    assert body["prevent"] is not None
    assert 0 < body["prevent"]["ten_year_total_cvd"] < 1
    assert body["missing_inputs"] == []


def test_prevent_unavailable_without_hdl(client):
    body = client.post("/predict", json={**FULL, "hdl_cholesterol": None}).json()
    assert body["prevent"] is None
    assert "HDL" in body["prevent_unavailable_reason"]


def test_lower_bp_lowers_risk(client):
    r = client.post("/what-if", json={"profile": FULL, "changes": {"sbp": 118, "dbp": 76, "smoker": False}})
    assert r.status_code == 200, r.text
    assert r.json()["risk_change"] < 0


def test_monotone_smoking(client):
    non = client.post("/predict", json={**FULL, "smoker": False}).json()["risk_probability"]
    yes = client.post("/predict", json={**FULL, "smoker": True}).json()["risk_probability"]
    assert yes >= non


def test_validation(client):
    assert client.post("/predict", json={**BASE, "sbp": 120}).status_code == 422  # dbp missing
    assert client.post("/predict", json={**BASE, "age": 10}).status_code == 422
    r = client.post("/what-if", json={"profile": BASE, "changes": {"nonsense": 1}})
    assert r.status_code == 422
