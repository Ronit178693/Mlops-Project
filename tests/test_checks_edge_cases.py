"""Edge-case tests for checks.py, data.py, and monitor.py."""

import numpy as np
import pandas as pd

from src.pharmacy.checks import (
    check_duplicate_rows,
    check_sentinel_value,
    check_target_typos,
    check_unit_mixup,
    longest_run,
)
from src.pharmacy.data import find_leaking_columns, normalize_category, replace_sentinels
from src.pharmacy.monitor import mae_by_locality, psi


def test_longest_run_planted_and_edge_cases():
    # 1. Planted run: 2026-01-05 to 2026-01-10 with same value (6 days)
    dates = [f"2026-01-{i:02d}" for i in range(1, 15)]
    values = [1, 2, 3, 4, 99, 99, 99, 99, 99, 99, 5, 6, 7, 8]
    df = pd.DataFrame({"date": dates, "sensor": values})
    start, end, days = longest_run(df, "sensor", "date")
    assert start == "2026-01-05"
    assert end == "2026-01-10"
    assert days == 6

    # 2. NaN-only blocks are skipped
    df_nan = pd.DataFrame({
        "date": ["2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04"],
        "sensor": [np.nan, np.nan, np.nan, np.nan],
    })
    start, end, days = longest_run(df_nan, "sensor", "date")
    assert start is None and end is None and days == 0

    # 3. Column with no repeats returns days == 1
    df_no_repeat = pd.DataFrame({
        "date": ["2026-01-01", "2026-01-02", "2026-01-03"],
        "sensor": [10, 20, 30],
    })
    start, end, days = longest_run(df_no_repeat, "sensor", "date")
    assert days == 1


def test_check_target_typos():
    rng = np.random.default_rng(42)
    # Clean data: uniform distribution -> present is False
    normal = rng.uniform(100, 200, 100)
    df_clean = pd.DataFrame({"target": normal})
    res_clean = check_target_typos(df_clean, "target", gap_ratio=1.5, max_share=0.05)
    assert res_clean["present"] is False
    assert res_clean["count"] is None

    # Planted 10x typos: 3 values far above the rest
    typos = np.array([1500.0, 1600.0, 1700.0])
    df_typo = pd.DataFrame({"target": np.concatenate([normal, typos])})
    res_typo = check_target_typos(df_typo, "target", gap_ratio=1.5, max_share=0.05)
    assert res_typo["present"] is True
    assert res_typo["count"] == 3


def test_check_unit_mixup():
    rng = np.random.default_rng(42)
    groups = ["Old Town"] * 30 + ["New Town"] * 30 + ["Cantonment"] * 30
    dist = rng.uniform(8.0, 12.0, 90)
    df = pd.DataFrame({"locality": groups, "distance": dist})

    # Group Cantonment is 1000x too small (factor 1/1000)
    df.loc[df["locality"] == "Cantonment", "distance"] /= 1000.0

    res = check_unit_mixup(
        df,
        numeric_cols=["distance"],
        group_col="locality",
        factors=[10, 12, 60, 100, 1000],
        tolerance=0.15,
        sentinels=[-1, 9999],
    )
    assert res["present"] is True
    assert res["column"] == "distance"
    assert res["group_value"] == "Cantonment"
    assert res["factor"] == 0.001

    # Sentinel 9999 values do not fake a unit problem
    df_sentinel = pd.DataFrame({
        "locality": ["Old Town"] * 30 + ["New Town"] * 30 + ["Cantonment"] * 30,
        "distance": rng.uniform(8.0, 12.0, 90),
    })
    df_sentinel.loc[:10, "distance"] = 9999
    res_sentinel = check_unit_mixup(
        df_sentinel,
        numeric_cols=["distance"],
        group_col="locality",
        factors=[10, 12, 60, 100, 1000],
        tolerance=0.15,
        sentinels=[-1, 9999],
    )
    assert res_sentinel["present"] is False


def test_check_sentinel_value():
    # Picks the most frequent candidate
    df = pd.DataFrame({
        "temp_c": [9999] * 10 + [-1] * 6 + [25.0] * 20
    })
    res = check_sentinel_value(df, ["temp_c"], candidates=[-1, 9999], min_count=5)
    assert res["present"] is True
    assert res["column"] == "temp_c"
    assert res["value"] == 9999
    assert res["count"] == 10

    # Below min_count -> absent
    df_few = pd.DataFrame({
        "temp_c": [9999] * 3 + [-1] * 2 + [25.0] * 20
    })
    res_few = check_sentinel_value(df_few, ["temp_c"], candidates=[-1, 9999], min_count=5)
    assert res_few["present"] is False
    assert res_few["column"] is None
    assert res_few["value"] is None
    assert res_few["count"] is None


def test_check_duplicate_rows():
    # 4 distinct rows + 2 duplicates
    df = pd.DataFrame({
        "a": [1, 2, 3, 4, 1, 2],
        "b": ["w", "x", "y", "z", "w", "x"],
    })
    res = check_duplicate_rows(df)
    assert res["present"] is True
    assert res["count"] == 2


def test_find_leaking_columns_spearman_robustness():
    rng = np.random.default_rng(42)
    n = 100
    target = rng.uniform(50, 200, n)
    leak = target + 1.0

    df = pd.DataFrame({"target": target, "leak_col": leak, "holdout_col": rng.uniform(0, 1, n)})

    # Inflate a few target values 10x; Spearman rank correlation stays robust
    df.loc[0:2, "target"] *= 10.0

    leaks = find_leaking_columns(
        df,
        holdout_columns=["holdout_col"],
        target="target",
        min_corr=0.95,
    )
    assert "leak_col" in leaks


def test_normalize_category():
    levels = ["chain", "independent", "hospital_store"]

    assert pd.isna(normalize_category(None, levels))
    assert pd.isna(normalize_category(np.nan, levels))
    assert pd.isna(normalize_category("", levels))
    assert pd.isna(normalize_category("   ", levels))
    assert normalize_category("cha.", levels) == "chain"
    assert normalize_category("hos.", levels) == "hospital_store"
    assert normalize_category("hospital\tstore", levels) == "hospital_store"
    assert normalize_category("  hospital   store  ", levels) == "hospital_store"


def test_replace_sentinels_does_not_modify_input():
    df = pd.DataFrame({
        "temp_c": [9999.0] * 6 + [20.0] * 10,
        "stock": [100] * 16,
    })
    df_copy = df.copy()
    result = replace_sentinels(df, ["temp_c"], sentinel_values=[9999.0], min_count=5)

    pd.testing.assert_frame_equal(df, df_copy)
    assert result["temp_c"].isna().sum() == 6


def test_psi_and_mae_by_locality():
    rng = np.random.default_rng(42)
    s1 = rng.normal(10, 2, 500)
    s2 = rng.normal(10, 2, 500)

    val1 = psi(s1, s2)
    val2 = psi(s2, s1)
    assert isinstance(val1, float)
    assert isinstance(val2, float)
    # Symmetric-ish for stable data
    assert abs(val1 - val2) < 0.05
    assert val1 < 0.1

    later_df = pd.DataFrame({
        "locality": ["Old Town", "New Town", "Cantonment", "Old Town"],
        "units_sold": [10.12345, 20.67891, 30.11111, 40.99999],
    })
    preds = [10.0, 20.0, 30.0, 40.0]
    res = mae_by_locality(later_df, preds, "units_sold", ["Old Town", "New Town", "Cantonment"])
    for val in res.values():
        assert isinstance(val, float)
        assert val == round(val, 4)
