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


def test_predict_rejects_inf_and_nan(client, fake_model):
    inf_body = json.dumps({**VALID, "temp_c": float("inf")})
    res_inf = client.post(
        "/predict",
        content=inf_body,
        headers={"content-type": "application/json"},
    )
    assert res_inf.status_code == 422

    nan_body = json.dumps({**VALID, "temp_c": float("nan")})
    res_nan = client.post(
        "/predict",
        content=nan_body,
        headers={"content-type": "application/json"},
    )
    assert res_nan.status_code == 422


def test_request_id_header(client, fake_model):
    res = client.post("/predict", json=VALID)
    assert res.status_code == 200
    assert "X-Request-ID" in res.headers
    assert len(res.headers["X-Request-ID"]) > 0

    custom_id = "test-custom-id-987"
    res_custom = client.post("/predict", json=VALID, headers={"X-Request-ID": custom_id})
    assert res_custom.status_code == 200
    assert res_custom.headers.get("X-Request-ID") == custom_id


def test_validation_error_logs_single_warning_without_field_values(client, fake_model):
    lines = []

    class ListHandler(logging.Handler):
        def emit(self, record):
            lines.append(self.format(record))

    handler = ListHandler()
    handler.setFormatter(JsonFormatter())
    logger.addHandler(handler)
    try:
        bad_val = 1.0
        response = client.post("/predict", json={**VALID, "temp_c": bad_val})
    finally:
        logger.removeHandler(handler)

    assert response.status_code == 422
    assert len(lines) == 1
    entry = json.loads(lines[0])
    assert entry["level"] == "WARNING"
    assert entry["message"] == "validation_failed"
    assert "temp_c" in entry.get("fields", [])
    assert str(bad_val) not in lines[0]


def test_model_exception_returns_500():
    class BrokenModel:
        def predict(self, df):
            raise RuntimeError("forced model error")

    broken_client = TestClient(app, raise_server_exceptions=False)
    app.dependency_overrides[get_model] = lambda: BrokenModel()
    try:
        response = broken_client.post("/predict", json=VALID)
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 500
    assert response.json() == {"detail": "internal error"}


def test_health_includes_status_and_version(client):
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["model_file_present"] is True
    assert data.get("version") == app.version


def test_model_info_endpoint(client, fake_model):
    response = client.get("/model-info")
    assert response.status_code == 200
    data = response.json()
    assert data["model_class"] == "FakeModel"
    assert "features" in data
    assert data["app_version"] == app.version

