"""Tests for the model pipeline. They train on tiny made-up data, so they run fast."""

import hashlib

import numpy as np
import pandas as pd
import pytest

from pharmacy import load_params
from pharmacy.data import feature_columns
from pharmacy.train import build_pipeline, data_sha256

PARAMS = load_params()


def make_training_data(n=60):
    rng = np.random.default_rng(1)
    X = pd.DataFrame({
        "flu_cases_reported": rng.integers(0, 200, n),
        "temp_c": rng.uniform(5, 40, n),
        "nearby_clinics": rng.integers(0, 12, n),
        "discount_pct": rng.uniform(0, 25, n),
        "stock_lines": rng.integers(200, 3000, n),
        "distance_to_hospital_km": rng.uniform(0.1, 10, n),
        "shop_type": rng.choice(["chain", "independent", "hospital_store"], n),
        "locality": rng.choice(["Old Town", "New Town", "Cantonment"], n),
    })
    y = 2 * X["flu_cases_reported"] + 100
    return X, y


@pytest.mark.parametrize("model_cfg", PARAMS["models"], ids=lambda m: m["name"])
def test_every_model_in_params_trains_and_predicts(model_cfg):
    X, y = make_training_data()
    pipeline = build_pipeline(model_cfg, PARAMS).fit(X, y)
    preds = pipeline.predict(X)
    assert len(preds) == len(X)
    assert np.isfinite(preds).all()


def test_pipeline_handles_missing_and_unknown_values():
    """The interface contract: 8 raw columns in, one number per row out,
    even with a NaN (from a sentinel) or a category never seen in training."""
    X, y = make_training_data()
    pipeline = build_pipeline(PARAMS["models"][0], PARAMS).fit(X, y)
    row = X.head(1).copy()
    row["temp_c"] = np.nan
    row["shop_type"] = "brand_new_type"
    pred = pipeline.predict(row[feature_columns(PARAMS)])
    assert pred.shape == (1,) and np.isfinite(pred[0])


def test_data_sha256_matches_hashlib(tmp_path):
    f = tmp_path / "train.csv"
    content = b"a,b\n1,2\n" * 150_000  # crosses the reader's 1 MiB chunk boundary
    f.write_bytes(content)
    assert data_sha256(f) == hashlib.sha256(content).hexdigest()
