"""API tests with FastAPI's TestClient.

Most tests swap the real model for a tiny fake one (dependency override), so they
check the API itself: the schema, the client's two rules, and the JSON log line.
One test uses the real models/model.joblib if it is there.
"""

import json
import logging

import pytest
from fastapi.testclient import TestClient

from app.logging_config import JsonFormatter
from app.main import MODEL_PATH, app, get_model, logger

VALID = {
    "flu_cases_reported": 120,
    "temp_c": 10.5,
    "nearby_clinics": 5,
    "discount_pct": 10.0,
    "stock_lines": 1500,
    "distance_to_hospital_km": 3.2,
    "shop_type": "chain",
    "locality": "Old Town",
}


class FakeModel:
    """Always predicts the same number; records the columns it was given."""

    def __init__(self, value=400.0):
        self.value = value
        self.columns = None

    def predict(self, df):
        self.columns = list(df.columns)
        return [self.value] * len(df)


@pytest.fixture
def fake_model():
    model = FakeModel()
    app.dependency_overrides[get_model] = lambda: model
    yield model
    app.dependency_overrides.clear()


@pytest.fixture
def client():
    return TestClient(app)


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_health_rejects_missing_model(client, monkeypatch, tmp_path):
    monkeypatch.setattr("app.main.MODEL_PATH", tmp_path / "missing.joblib")
    response = client.get("/health")
    assert response.status_code == 503
    assert response.json() == {"detail": "model file unavailable"}


def test_predict_valid_request(client, fake_model):
    response = client.post("/predict", json=VALID)
    assert response.status_code == 200
    assert response.json() == {"prediction": 400.0}
    assert fake_model.columns == list(VALID)       # the model gets the 8 columns in order


def test_negative_prediction_is_clipped_to_zero(client, fake_model):
    fake_model.value = -25.0
    assert client.post("/predict", json=VALID).json()["prediction"] == 0.0


@pytest.mark.parametrize("field, bad_value", [
    ("distance_to_hospital_km", 20.5),   # client rule 1: above 20 is impossible
    ("temp_c", 2.4),                     # client rule 2: below 2.5 is a typing mistake
    ("shop_type", "pharmacy"),           # not a real shop type
    ("locality", "old town"),            # must use the exact spelling
])
def test_bad_values_get_422(client, fake_model, field, bad_value):
    response = client.post("/predict", json={**VALID, field: bad_value})
    assert response.status_code == 422


def test_limits_themselves_are_allowed(client, fake_model):
    edge = {**VALID, "distance_to_hospital_km": 20, "temp_c": 2.5}
    assert client.post("/predict", json=edge).status_code == 200


def test_missing_field_gets_422(client, fake_model):
    body = {k: v for k, v in VALID.items() if k != "locality"}
    assert client.post("/predict", json=body).status_code == 422


def test_extra_field_gets_422(client, fake_model):
    assert client.post("/predict", json={**VALID, "units_sold": 300}).status_code == 422


def test_each_prediction_writes_one_json_log_line(client, fake_model):
    lines = []

    class ListHandler(logging.Handler):
        def emit(self, record):
            lines.append(self.format(record))

    handler = ListHandler()
    handler.setFormatter(JsonFormatter())
    logger.addHandler(handler)
    try:
        client.post("/predict", json=VALID)
    finally:
        logger.removeHandler(handler)

    assert len(lines) == 1
    entry = json.loads(lines[0])                    # it really is valid JSON
    assert entry["message"] == "prediction"
    assert entry["level"] == "INFO"
    assert entry["prediction"] == 400.0
    assert entry["inputs"]["locality"] == "Old Town"


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="models/model.joblib not present")
def test_predict_with_real_model(client):
    response = client.post("/predict", json=VALID)
    assert response.status_code == 200
    assert response.json()["prediction"] >= 0
