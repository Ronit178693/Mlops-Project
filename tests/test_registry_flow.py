"""Tests for MLflow tracking, registry flow, and model persistence (train.py)."""

import copy
import joblib
import mlflow
from mlflow.tracking import MlflowClient
import numpy as np
import pandas as pd
import pytest

from src.pharmacy import load_params
from src.pharmacy.data import feature_columns
from src.pharmacy.train import register_champion, save_model, train_one_run


@pytest.fixture
def mlflow_env(tmp_path, monkeypatch):
    """Temporary SQLite MLflow store restoring the original URI upon completion."""
    old_uri = mlflow.get_tracking_uri()
    monkeypatch.chdir(tmp_path)
    db_file = tmp_path / "t.db"
    art_dir = tmp_path / "art"
    art_dir.mkdir(parents=True, exist_ok=True)

    db_uri = f"sqlite:///{db_file.as_posix()}"
    mlflow.set_tracking_uri(db_uri)
    exp_id = mlflow.create_experiment("temp_exp", artifact_location=art_dir.as_posix())
    mlflow.set_experiment("temp_exp")

    yield {"tmp_path": tmp_path, "exp_id": exp_id}

    mlflow.set_tracking_uri(old_uri)


def make_synthetic_data(n=60, seed=1):
    """Create a synthetic DataFrame matching the contract interface."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "flu_cases_reported": rng.integers(0, 200, n),
        "temp_c": rng.uniform(5, 40, n),
        "nearby_clinics": rng.integers(0, 12, n),
        "discount_pct": rng.uniform(0, 25, n),
        "stock_lines": rng.integers(200, 3000, n),
        "distance_to_hospital_km": rng.uniform(0.1, 10, n),
        "shop_type": rng.choice(["chain", "independent", "hospital_store"], n),
        "locality": rng.choice(["Old Town", "New Town", "Cantonment"], n),
    })
    df["units_sold"] = 2.0 * df["flu_cases_reported"] + 100.0
    return df


def test_registry_flow_and_save_model(mlflow_env, tmp_path):
    params = copy.deepcopy(load_params())
    params["registered_model_name"] = "test-pharmacy-model-unique"
    params["champion_alias"] = "champion"
    model_path = tmp_path / "saved_models" / "model.joblib"
    params["paths"]["model"] = str(model_path)

    train_df = make_synthetic_data(n=60, seed=42)
    later_df = make_synthetic_data(n=20, seed=43)
    sha = "a" * 64

    ridge_cfg = {"name": "test_ridge", "type": "Ridge", "params": {"alpha": 1.0}}
    result = train_one_run(ridge_cfg, train_df, later_df, params, sha)

    # 1. Register champion
    version = register_champion(result, params)
    assert version == 1, f"Expected registered version 1, got {version}"

    client = MlflowClient()
    champion_ver = client.get_model_version_by_alias(params["registered_model_name"], "champion")
    assert int(champion_ver.version) == 1, (
        f"Alias 'champion' should point to version 1, got {champion_ver.version}"
    )

    run = client.get_run(result["run_id"])
    assert run.data.params.get("data_sha256") == sha, (
        "Run params must contain data_sha256"
    )
    assert "mae_cv" in run.data.metrics, "Run metrics must contain mae_cv"
    assert "mae_later" in run.data.metrics, "Run metrics must contain mae_later"

    # 2. Save model and round-trip load
    saved = save_model(result["pipeline"], params)
    assert saved.is_file(), f"Model file was not created at {saved}"

    loaded_pipeline = joblib.load(saved)
    feats = feature_columns(params)
    preds = loaded_pipeline.predict(later_df[feats])
    assert len(preds) == len(later_df), "Predicted rows should match input rows"
    assert np.isfinite(preds).all(), "All predictions must be finite numbers"
