"""Tests for the cleaning code. They build tiny DataFrames, so no CSV files are needed."""

import numpy as np
import pandas as pd

from pharmacy import load_params
from pharmacy.data import clean_later, clean_train, normalize_category

PARAMS = load_params()
HOLDOUT_COLUMNS = ["record_id", "date"] + PARAMS["numeric_features"] + PARAMS["categorical_features"]


def make_raw(n=12):
    """A small messy train-like table: a leak, a sentinel, a duplicate and bad spellings."""
    rng = np.random.default_rng(0)
    units = rng.integers(100, 600, n)
    df = pd.DataFrame({
        "record_id": [f"R{i:05d}" for i in range(n)],
        "date": ["2026-01-01"] * n,
        "flu_cases_reported": rng.integers(0, 200, n),
        "temp_c": rng.uniform(5, 40, n).round(1),
        "nearby_clinics": rng.integers(0, 12, n),
        "discount_pct": rng.uniform(0, 25, n).round(1),
        "stock_lines": rng.integers(200, 3000, n),
        "distance_to_hospital_km": rng.uniform(0.1, 10, n).round(2),
        "shop_type": ["chain", " CHAIN", "hos.", "Hospital_Store", "independent ", "ind."] * (n // 6),
        "locality": ["Old Town", "New Town", "Cantonment"] * (n // 3),
        "units_billed_in_gst_return": units + 2,   # almost equal to the target -> a leak
        "units_sold": units,
    })
    df.loc[:5, "temp_c"] = 9999                    # 6 sentinel rows (more than sentinel_min_count)
    return pd.concat([df, df.iloc[[0]]], ignore_index=True)   # 1 duplicate row


def test_normalize_category_maps_messy_spellings():
    levels = PARAMS["category_levels"]["shop_type"]
    assert normalize_category(" Hospital Store ", levels) == "hospital_store"
    assert normalize_category("Hospital\t Store", levels) == "hospital_store"
    assert normalize_category("HOSPITAL_STORE", levels) == "hospital_store"
    assert normalize_category("cha.", levels) == "chain"
    assert normalize_category("ind.", levels) == "independent"
    assert pd.isna(normalize_category("pharmacy", levels))   # unknown -> NaN


def test_clean_train_fixes_every_problem():
    raw = make_raw()
    clean = clean_train(raw, params=PARAMS, holdout_columns=HOLDOUT_COLUMNS)

    assert "units_billed_in_gst_return" not in clean.columns        # leak dropped
    assert not (clean["temp_c"] == 9999).any()                       # sentinel gone...
    assert clean["temp_c"].isna().sum() == 6                         # ...and now NaN
    assert clean.duplicated().sum() == 0 and len(clean) == len(raw) - 1   # duplicate dropped
    assert set(clean["shop_type"]) == {"chain", "hospital_store", "independent"}


def test_clean_train_does_not_change_its_input():
    raw = make_raw()
    before = raw.copy()
    clean_train(raw, params=PARAMS, holdout_columns=HOLDOUT_COLUMNS)
    pd.testing.assert_frame_equal(raw, before)


def test_single_odd_value_is_not_treated_as_sentinel():
    raw = make_raw()
    raw.loc[7, "stock_lines"] = 999    # appears once: a real stock count, not a sentinel
    clean = clean_train(raw, params=PARAMS, holdout_columns=HOLDOUT_COLUMNS)
    assert (clean["stock_lines"] == 999).sum() == 1


def test_clean_later_keeps_the_target():
    raw = make_raw()
    clean = clean_later(raw, params=PARAMS, holdout_columns=HOLDOUT_COLUMNS)
    assert "units_billed_in_gst_return" not in clean.columns
    assert clean["units_sold"].tolist() == raw["units_sold"].tolist()
