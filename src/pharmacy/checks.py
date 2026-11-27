"""The seven data checks (handbook section 7), run on the ORIGINAL train.csv.

Each check is one function that returns a dict with exactly the keys that
findings.yaml asks for. Nothing is hard-coded: every answer comes from the data.

Run from the project root (with src/ on PYTHONPATH):
    python -m pharmacy.checks       -> prints the results and writes data_issues
                                       into reports/findings.yaml
"""

import numpy as np
import pandas as pd

from pharmacy import load_params, project_path
from pharmacy.data import find_leaking_columns, normalize_category


# 1. Leaking column ---------------------------------------------------------
def check_leaking_column(train, holdout_columns, target, min_corr):
    """Missing from the holdout AND almost equal to the target (same rule data.py uses)."""
    leaks = find_leaking_columns(train, holdout_columns, target, min_corr)
    if leaks:
        return {"present": True, "column": leaks[0]}
    return {"present": False, "column": None}


# 2. Unit mix-up ------------------------------------------------------------
def unit_mixup_table(train, numeric_cols, group_col):
    """Min, mean and max of every numeric column per group (handy to show in the viva)."""
    return train.groupby(group_col)[numeric_cols].agg(["min", "mean", "max"]).T


def check_unit_mixup(train, numeric_cols, group_col, factors, tolerance, sentinels):
    """One group's values are about 10/12/60/100/1000 times off the other groups.

    We compare MEDIANS, with sentinel numbers removed first, so a few 9999s
    can't fake a unit problem. Each group is compared with the median of all
    the group medians: if only one group is off, that middle value is a normal
    group's, so the broken group can't drag the reference along with it.
    `factor` is the exact conversion, not the rough ratio.
    """
    for col in numeric_cols:
        values = train[col].where(~train[col].isin(sentinels))
        group_medians = values.groupby(train[group_col]).median()
        reference = group_medians.median()
        if not reference:                                   # skip 0 or NaN
            continue
        for group, group_median in group_medians.items():
            ratio = group_median / reference
            for factor in factors:
                # ratio > 1: this group's numbers are too big; ratio < 1: too small
                for exact in (factor, 1 / factor):
                    if abs(ratio / exact - 1) <= tolerance:
                        return {"present": True, "column": col, "group_value": str(group),
                                "factor": exact}
    return {"present": False, "column": None, "group_value": None, "factor": None}


# 3. Sentinel value ---------------------------------------------------------
def check_sentinel_value(train, numeric_cols, candidates, min_count):
    """An impossible number (like 9999) repeated many times instead of a blank."""
    best = None
    for col in numeric_cols:
        for value in candidates:
            count = int((train[col] == value).sum())
            if count >= min_count and (best is None or count > best["count"]):
                best = {"present": True, "column": col, "value": value, "count": count}
    return best or {"present": False, "column": None, "value": None, "count": None}


# 4. Duplicate rows ---------------------------------------------------------
def check_duplicate_rows(train):
    """Number of EXTRA copies (the rows we would delete)."""
    count = int(train.duplicated().sum())
    return {"present": count > 0, "count": count if count > 0 else None}


# 5. Stuck sensor -----------------------------------------------------------
def longest_run(train, col, date_col):
    """Longest block of date-sorted rows with the same value in `col`.

    Returns (first_date, last_date, number_of_days).
    """
    data = train.sort_values(date_col, kind="stable")
    block_id = (data[col] != data[col].shift()).cumsum()   # new block whenever the value changes
    best = (None, None, 0)
    for _, block in data.groupby(block_id):
        if block[col].isna().all():
            continue
        days = block[date_col].nunique()
        if days > best[2]:
            best = (block[date_col].min(), block[date_col].max(), days)
    return best


def check_stuck_sensor(train, numeric_cols, date_col, min_days, sentinels):
    """A column shows the same value on every row for a long run of days."""
    best = None
    for col in numeric_cols:
        data = train.copy()
        data[col] = data[col].where(~data[col].isin(sentinels))  # sentinels are a different problem
        start, end, days = longest_run(data, col, date_col)
        if days >= min_days and (best is None or days > best[3]):
            best = (col, start, end, days)
    if best is None:
        return {"present": False, "column": None, "start_date": None, "end_date": None}
    return {"present": True, "column": best[0], "start_date": str(best[1]), "end_date": str(best[2])}


# 6. Target typos -----------------------------------------------------------
def check_target_typos(train, target, gap_ratio, max_share):
    """A small cluster of targets far above the rest, with a big empty gap below it.

    We sort the target and look at the ratio between neighbouring values. A
    "gap" is a jump of at least gap_ratio with at most max_share of the rows
    above it. If there are several (the typos themselves can be spread out),
    we take the LOWEST one, so the whole cluster is counted.
    """
    values = np.sort(train[target].dropna().to_numpy(dtype=float))
    values = values[values > 0]
    jumps = values[1:] / values[:-1]                  # ratio of each value to the one below it
    n_above = len(values) - np.arange(1, len(values))  # rows above each possible gap
    gaps = np.where((jumps >= gap_ratio) & (n_above <= max_share * len(values)))[0]
    if len(gaps) > 0:
        return {"present": True, "count": int(n_above[gaps[0]])}
    return {"present": False, "count": None}


# 7. Spelling variants ------------------------------------------------------
def check_spelling_variants(train, later, levels_by_col):
    """More raw spellings than real categories. later.csv has the clean spellings,
    so its number of distinct values is the number of true levels."""
    for col, levels in levels_by_col.items():
        mapped = train[col].map(lambda v: normalize_category(v, levels))
        if train[col].nunique() > later[col].nunique() and mapped.notna().all():
            return {"present": True, "column": col, "true_levels": int(mapped.nunique())}
    return {"present": False, "column": None, "true_levels": None}


# Run all seven ------------------------------------------------------------
def run_all_checks(train=None, later=None, holdout_columns=None, params=None):
    """Run every check; returns a dict shaped like findings.yaml's data_issues."""
    p = params or load_params()
    c, rules = p["checks"], p["cleaning"]
    if train is None:
        train = pd.read_csv(project_path(p["paths"]["train"]))
    if later is None:
        later = pd.read_csv(project_path(p["paths"]["later"]))
    if holdout_columns is None:
        holdout_columns = list(pd.read_csv(project_path(p["paths"]["holdout"]), nrows=0).columns)

    numeric, sentinels = p["numeric_features"], rules["sentinel_values"]
    return {
        "leaking_column": check_leaking_column(train, holdout_columns, p["target"],
                                               rules["leak_min_corr"]),
        "unit_mixup": check_unit_mixup(train, numeric, c["group_column"], c["unit_factors"],
                                       c["unit_ratio_tolerance"], sentinels),
        "sentinel_value": check_sentinel_value(train, numeric, sentinels,
                                               rules["sentinel_min_count"]),
        "duplicate_rows": check_duplicate_rows(train),
        "stuck_sensor": check_stuck_sensor(train, numeric, "date", c["stuck_min_days"], sentinels),
        "target_typos": check_target_typos(train, p["target"], c["typo_gap_ratio"],
                                           c["typo_max_share"]),
        "spelling_variants": check_spelling_variants(train, later, p["category_levels"]),
    }


if __name__ == "__main__":
    import pprint

    from pharmacy.findings import update_findings

    results = run_all_checks()
    pprint.pprint(results, sort_dicts=False)
    update_findings({"data_issues": results})
    print("data_issues written to reports/findings.yaml")
