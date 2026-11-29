"""Tests for the seven data checks and the PSI drift measure. No CSV files needed."""

import numpy as np
import pandas as pd
import pytest

from pharmacy import load_params
from pharmacy.checks import run_all_checks
from pharmacy.monitor import mae_by_locality, psi, should_promote

PARAMS = load_params()
FEATURES = PARAMS["numeric_features"] + PARAMS["categorical_features"]
HOLDOUT_COLUMNS = ["record_id", "date"] + FEATURES


def make_clean(n=1500, seed=0):
    """A clean, train-like table: 300 days, 5 rows a day, no problems.
    (Enough rows that each locality's median is steady, like the real file.)"""
    rng = np.random.default_rng(seed)
    units = rng.integers(100, 600, n)
    return pd.DataFrame({
        "record_id": [f"R{i:05d}" for i in range(n)],
        "date": pd.date_range("2026-01-01", periods=n // 5).repeat(5).strftime("%Y-%m-%d"),
        "flu_cases_reported": rng.integers(0, 200, n),
        "temp_c": rng.uniform(5, 40, n).round(1),
        "nearby_clinics": rng.integers(0, 12, n),
        "discount_pct": rng.uniform(0, 25, n).round(1),
        "stock_lines": rng.integers(200, 3000, n),
        "distance_to_hospital_km": rng.uniform(0.1, 10, n).round(2),
        "shop_type": rng.choice(["chain", "independent", "hospital_store"], n),
        "locality": rng.choice(["Old Town", "New Town", "Cantonment"], n),
        "units_sold": units,
    })


def run(train):
    return run_all_checks(train=train, later=make_clean(seed=1),
                          holdout_columns=HOLDOUT_COLUMNS, params=PARAMS)


def test_clean_data_has_no_problems():
    results = run(make_clean())
    assert all(not r["present"] for r in results.values())


def test_planted_problems_are_found():
    df = make_clean()
    df["units_billed"] = df["units_sold"] + 1                                  # leak
    df.loc[df["locality"] == "New Town", "distance_to_hospital_km"] *= 1000    # km -> m
    df.loc[:9, "temp_c"] = 9999                                                # sentinel
    stuck = (df["date"] >= "2026-01-10") & (df["date"] <= "2026-01-20")
    df.loc[stuck, "nearby_clinics"] = 7                                        # stuck sensor
    df.loc[20:25, "units_sold"] *= 10                                          # target typos
    df.loc[30:35, "shop_type"] = "CHAIN "                                      # spelling
    df = pd.concat([df, df.iloc[[50, 51]]], ignore_index=True)                 # 2 duplicates

    r = run(df)
    assert r["leaking_column"] == {"present": True, "column": "units_billed"}
    assert r["unit_mixup"] == {"present": True, "column": "distance_to_hospital_km",
                               "group_value": "New Town", "factor": 1000}
    assert r["sentinel_value"] == {"present": True, "column": "temp_c", "value": 9999, "count": 10}
    assert r["duplicate_rows"] == {"present": True, "count": 2}
    assert r["stuck_sensor"] == {"present": True, "column": "nearby_clinics",
                                 "start_date": "2026-01-10", "end_date": "2026-01-20"}
    assert r["target_typos"] == {"present": True, "count": 6}
    assert r["spelling_variants"] == {"present": True, "column": "shop_type", "true_levels": 3}


def test_psi_is_zero_for_same_data_and_large_for_a_shift():
    rng = np.random.default_rng(0)
    old = rng.normal(5, 1, 1000)
    assert psi(old, old) < 1e-9
    assert psi(old, rng.normal(5, 1, 1000)) < 0.1       # same distribution: stable
    assert psi(old, old + 3) > 0.25                     # shifted: big drift


def test_psi_detects_drift_in_constant_and_binary_columns():
    constant = np.full(100, 5.0)
    assert psi(constant, constant) == 0
    assert psi(constant, constant + 1) > 0.25
    assert psi(constant, constant - 1) > 0.25

    binary = np.array([0] * 50 + [1] * 50)
    changed = np.array([0] * 90 + [1] * 10)
    assert psi(binary, binary) == 0
    assert psi(binary, changed) > 0.25


def test_psi_requires_observations_in_both_datasets():
    with pytest.raises(ValueError, match="non-missing"):
        psi([1, 2], [np.nan])


def test_mae_by_locality_checks_each_group():
    later = pd.DataFrame({"locality": ["Old Town", "New Town", "Old Town"],
                          "units_sold": [10, 20, 30]})
    assert mae_by_locality(later, [8, 25, 26], "units_sold",
                           ["Old Town", "New Town"]) == {"Old Town": 3.0, "New Town": 5.0}
    with pytest.raises(ValueError, match="Cantonment"):
        mae_by_locality(later, [8, 25, 26], "units_sold",
                        ["Old Town", "New Town", "Cantonment"])


def test_promotion_requires_five_percent_improvement():
    assert should_promote(100, 95, 0.05)
    assert not should_promote(100, 95.01, 0.05)
    assert not should_promote(0, 0, 0.05)
