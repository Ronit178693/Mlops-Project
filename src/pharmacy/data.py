"""Loading and cleaning the data.

clean_train() fixes the problems we found in train.csv:
  1. leaking column  -> dropped (it is missing from the holdout and equals the target)
  2. sentinel value  -> turned into NaN (the model pipeline fills it in later)
  3. duplicate rows  -> dropped
  4. spelling variants of the text columns -> mapped to the real levels

Nothing is hard-coded: the leak and the sentinels are detected with the rules
in params.yaml. The original CSV files are only READ here, never written.
"""

import numpy as np
import pandas as pd

from pharmacy import load_params, project_path


def feature_columns(params=None):
    """The 8 model input columns, in the order of the interface contract."""
    p = params or load_params()
    return p["numeric_features"] + p["categorical_features"]


# ---------------------------------------------------------------------------
# Spelling variants
# ---------------------------------------------------------------------------
def _simplify(text):
    """'  Hospital Store ' -> 'hospital_store',  'hos.' -> 'hos'."""
    return str(text).strip().lower().replace(" ", "_").rstrip(".")


def normalize_category(value, levels):
    """Map one messy spelling to its real level, or NaN if nothing matches.

    1. Exact match after simplifying:  'HOSPITAL_STORE' -> 'hospital_store'
    2. Otherwise a short form: the one level that starts with it:  'cha.' -> 'chain'
    """
    if pd.isna(value):
        return np.nan
    simple = _simplify(value)
    for level in levels:
        if _simplify(level) == simple:
            return level
    matches = [level for level in levels if _simplify(level).startswith(simple)]
    if simple and len(matches) == 1:
        return matches[0]
    return np.nan


def normalize_spellings(df, levels_by_col):
    """Apply normalize_category to every text column listed in params.yaml."""
    df = df.copy()
    for col, levels in levels_by_col.items():
        if col in df.columns:
            df[col] = df[col].map(lambda v: normalize_category(v, levels))
    return df


# ---------------------------------------------------------------------------
# Leaking column and sentinel values
# ---------------------------------------------------------------------------
def find_leaking_columns(df, holdout_columns, target, min_corr):
    """Columns that are missing from the holdout AND almost equal to the target.

    Such a column is only filled in after the day is over, so we can't use it.
    We use rank (Spearman) correlation: a few huge typo values in the target
    can't hide the leak, because only the ORDER of the values matters.
    """
    leaks = []
    for col in df.columns:
        if col == target or col in holdout_columns:
            continue
        if (pd.api.types.is_numeric_dtype(df[col])
                and df[col].corr(df[target], method="spearman") >= min_corr):
            leaks.append(col)
    return leaks


def replace_sentinels(df, columns, sentinel_values, min_count):
    """Turn repeated impossible numbers (like 9999) into NaN.

    A value is only treated as a sentinel if it appears at least `min_count`
    times in that column, so a single genuine value is never thrown away.
    """
    df = df.copy()
    for col in columns:
        for value in sentinel_values:
            is_sentinel = df[col] == value
            if is_sentinel.sum() >= min_count:
                df.loc[is_sentinel, col] = np.nan
    return df


def _holdout_columns(params):
    """Read only the header row of the holdout file (its column names)."""
    return list(pd.read_csv(project_path(params["paths"]["holdout"]), nrows=0).columns)


# ---------------------------------------------------------------------------
# Cleaning train.csv
# ---------------------------------------------------------------------------
def clean_train(df, params=None, holdout_columns=None):
    """Clean the raw train.csv. Returns a NEW DataFrame (the input is not changed).

    holdout_columns: column names of the holdout file. If not given, they are
    read from the holdout CSV (tests pass them in so they need no CSV files).
    """
    p = params or load_params()
    rules = p["cleaning"]
    if holdout_columns is None:
        holdout_columns = _holdout_columns(p)

    # 1. Drop the leaking column(s)
    leaks = find_leaking_columns(df, holdout_columns, p["target"], rules["leak_min_corr"])
    df = df.drop(columns=leaks)

    # 2. Sentinel numbers -> NaN
    df = replace_sentinels(df, p["numeric_features"], rules["sentinel_values"],
                           rules["sentinel_min_count"])

    # 3. Drop exact duplicate rows (keep the first copy)
    df = df.drop_duplicates().reset_index(drop=True)

    # 4. One spelling per category
    df = normalize_spellings(df, p["category_levels"])
    return df


def load_clean_train(path=None, params=None):
    """Read train.csv from `path` (default: params.yaml) and return it cleaned."""
    p = params or load_params()
    raw = pd.read_csv(path or project_path(p["paths"]["train"]))
    return clean_train(raw, params=p)


# ---------------------------------------------------------------------------
# Cleaning later.csv (same NON-target cleaning)
# ---------------------------------------------------------------------------
def clean_later(df, params=None, holdout_columns=None):
    """Apply the same non-target cleaning to later.csv: drop the leak,
    sentinels -> NaN, normalise spellings. The target is left untouched."""
    p = params or load_params()
    rules = p["cleaning"]
    if holdout_columns is None:
        holdout_columns = _holdout_columns(p)
    leaks = find_leaking_columns(df, holdout_columns, p["target"], rules["leak_min_corr"])
    df = df.drop(columns=leaks)
    df = replace_sentinels(df, p["numeric_features"], rules["sentinel_values"],
                           rules["sentinel_min_count"])
    return normalize_spellings(df, p["category_levels"])


def load_clean_later(path=None, params=None):
    """Read later.csv and return it cleaned and sorted by date."""
    p = params or load_params()
    raw = pd.read_csv(path or project_path(p["paths"]["later"]))
    return clean_later(raw, params=p).sort_values("date", kind="stable").reset_index(drop=True)
