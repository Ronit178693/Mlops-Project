"""Monitoring, retraining and the final prediction (PROBLEM.md sections 7 and 8).

Run from the project root AFTER pharmacy.train (with src/ on PYTHONPATH):
    python -m pharmacy.monitor

Steps:
  (a) PSI (10 bins) for each numeric column: cleaned train.csv vs later.csv.
  (b) v1's MAE on later.csv for each locality -> the worst-served group.
  (c) Sort later.csv by date. Train v2 on cleaned train + the first 70% of later.
      Compare v1 and v2 on the last 30% (rows v2 never saw).
  (d) Promote v2 only if its MAE there is at least 5% lower than v1's.
      v2 is registered as version 2 either way; only the "champion" alias moves.
  (e) Predict holdout_features.csv with the @champion model.
  Finally the tracking and monitoring sections of reports/findings.yaml are filled in.
"""

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.metrics import mean_absolute_error

from pharmacy import load_params, project_path
from pharmacy.data import feature_columns, load_clean_later, load_clean_train, normalize_spellings
from pharmacy.findings import update_findings
from pharmacy.train import data_sha256, save_model, train_one_run


# (a) Drift -----------------------------------------------------------------
def psi(expected, actual, bins=10):
    """Population Stability Index of one column: training data vs new data.

    The bin edges are the deciles of the TRAINING data when there are enough
    distinct values. Constant and binary columns use bins that preserve their
    distinct values. Then
        PSI = sum over bins of (new% - train%) * ln(new% / train%)
    Empty bins get a tiny 0.0001% so we never divide by 0 or take log(0).
    Rule of thumb: below 0.1 stable, 0.1 to 0.25 some drift, above 0.25 big drift.
    """
    expected = pd.Series(expected).dropna().to_numpy(dtype=float)
    actual = pd.Series(actual).dropna().to_numpy(dtype=float)
    if not len(expected) or not len(actual):
        raise ValueError("PSI needs non-missing values in both datasets")
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if len(edges) == 1:
        # A constant training column has no quantile bins. Keep its exact value
        # separate so changes in either direction still register as drift.
        value = edges[0]
        train_pct = np.array([0.0, 1.0, 0.0])
        new_pct = np.array([(actual < value).mean(), (actual == value).mean(),
                            (actual > value).mean()])
    else:
        if len(edges) == 2:
            # A binary column collapses to two quantiles; one wide bin would
            # hide a change in the proportion of its two values.
            middle = edges[0] / 2 + edges[1] / 2
            edges = np.array([-np.inf, middle, np.inf])
        else:
            edges[0], edges[-1] = -np.inf, np.inf
        train_pct = np.histogram(expected, edges)[0] / len(expected)
        new_pct = np.histogram(actual, edges)[0] / len(actual)
    train_pct = np.clip(train_pct, 1e-6, None)
    new_pct = np.clip(new_pct, 1e-6, None)
    return float(np.sum((new_pct - train_pct) * np.log(new_pct / train_pct)))


def mae_by_locality(later, predictions, target, levels):
    """Report v1 error for every required locality, or flag missing coverage."""
    if len(predictions) != len(later):
        raise ValueError("Prediction count does not match later.csv")
    errors = np.abs(later[target].to_numpy() - np.asarray(predictions))
    result = {}
    for locality in levels:
        mask = later["locality"].to_numpy() == locality
        if not mask.any():
            raise ValueError(f"No later.csv rows for locality {locality!r}")
        result[locality] = round(float(errors[mask].mean()), 4)
    return result


def should_promote(mae_v1, mae_v2, min_improvement):
    """Require the requested relative MAE improvement on the check set."""
    return mae_v1 > 0 and mae_v2 <= (1 - min_improvement) * mae_v1


# Registry helpers ------------------------------------------------------------
def load_v1(params):
    """Version 1 from the registry, its run id, and the model settings it used."""
    client = MlflowClient()
    name = params["registered_model_name"]
    run_id = client.get_model_version(name, "1").tags["run_id"]   # tag set by train.py
    model_name = client.get_run(run_id).data.params["model_name"]
    config = next(m for m in params["models"] if m["name"] == model_name)
    return mlflow.sklearn.load_model(f"models:/{name}/1"), run_id, config


# (e) Holdout prediction ---------------------------------------------------------
def predict_holdout(params):
    """Predict holdout_features.csv with the @champion model; save record_id,prediction."""
    name, alias = params["registered_model_name"], params["champion_alias"]
    champion = mlflow.sklearn.load_model(f"models:/{name}@{alias}")
    holdout = pd.read_csv(project_path(params["paths"]["holdout"]))
    features = normalize_spellings(holdout, params["category_levels"])[feature_columns(params)]
    # a linear model can dip below 0 on unusual inputs; units sold can't be negative
    preds = np.clip(champion.predict(features), 0, None)
    out = pd.DataFrame({"record_id": holdout["record_id"], "prediction": preds.round(2)})
    path = project_path(params["paths"]["predictions"])
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    return out


def main():
    p = load_params()
    m = p["monitoring"]
    mlflow.set_tracking_uri(p["tracking_uri"])
    mlflow.set_experiment(p["experiment_name"])
    client = MlflowClient()
    name, target = p["registered_model_name"], p["target"]
    features = feature_columns(p)

    # v2 must become version 2, so stop if monitoring already ran
    if len(client.search_model_versions(f"name='{name}'")) != 1:
        raise SystemExit("Expected exactly one registered version (v1). Monitoring has "
                         "already run, or pharmacy.train has not.")

    train = load_clean_train(params=p)
    later = load_clean_later(params=p)          # cleaned and sorted by date
    v1, v1_run_id, v1_config = load_v1(p)

    # (a) PSI for every numeric column
    psi_values = {col: round(psi(train[col], later[col], m["psi_bins"]), 4)
                  for col in p["numeric_features"]}
    most_drifted = max(psi_values, key=psi_values.get)
    print("PSI:", psi_values)
    print("  most drifted:", most_drifted)

    # (b) v1's MAE on later.csv for each locality
    mae_by_group = mae_by_locality(later, v1.predict(later[features]), target,
                                   p["category_levels"]["locality"])
    worst_group = max(mae_by_group, key=mae_by_group.get)
    print("v1 MAE by locality:", mae_by_group)
    print("  worst served:", worst_group)

    # (c) first 70% of later.csv (by date) joins the training data; the last 30% is the check set
    cut = int(len(later) * m["retrain_fraction"])
    later_first, check = later.iloc[:cut], later.iloc[cut:]
    print(f"later.csv: {len(later_first)} rows to retrain, {len(check)} rows to compare "
          f"(from {check['date'].iloc[0]})")

    # v2 uses the same model settings as v1, but more (and newer) data.
    # Its mae_later is measured on the check rows only.
    sha = data_sha256(project_path(p["paths"]["train"]))
    v2_cfg = dict(v1_config, name=f"{v1_config['name']}_v2")
    v2_train = pd.concat([train, later_first], ignore_index=True)
    v2_result = train_one_run(v2_cfg, v2_train, check, p, sha)
    v2 = v2_result["pipeline"]

    mae_v1 = float(mean_absolute_error(check[target], v1.predict(check[features])))
    mae_v2 = float(mean_absolute_error(check[target], v2.predict(check[features])))
    with mlflow.start_run(run_id=v2_result["run_id"]):
        mlflow.log_metric("mae_v1_on_check", mae_v1)
        mlflow.log_metric("mae_v2_on_check", mae_v2)
    print(f"check-set MAE: v1={mae_v1:.2f}  v2={mae_v2:.2f}")

    # (d) the client's rule: promote only if v2 is at least 5% better
    v2_version = int(mlflow.register_model(v2_result["model_uri"], name).version)
    client.set_model_version_tag(name, v2_version, "run_id", v2_result["run_id"])
    promote = should_promote(mae_v1, mae_v2, m["promote_min_improvement"])
    if promote:
        client.set_registered_model_alias(name, p["champion_alias"], v2_version)
        save_model(v2, p)                       # the API now serves v2
    decision = "promote" if promote else "keep"
    champion_version = int(client.get_model_version_by_alias(name, p["champion_alias"]).version)
    improvement = (mae_v1 - mae_v2) / mae_v1 if mae_v1 else 0.0
    print(f"v2 is {improvement:.1%} better than v1 -> {decision} "
          f"(champion = version {champion_version})")

    # (e) final prediction with whichever model is @champion now
    out = predict_holdout(p)
    print(f"wrote {len(out)} holdout predictions")

    update_findings({
        "tracking": {
            "experiment_name": p["experiment_name"],
            "best_run_id": v1_run_id,           # the run behind version 1 (v1)
            "registered_model_name": name,
            "champion_version": champion_version,
        },
        "monitoring": {
            "psi": psi_values,
            "most_drifted_feature": most_drifted,
            "mae_by_group": mae_by_group,
            "worst_served_group": worst_group,
            "mae_v1_on_check": round(mae_v1, 4),
            "mae_v2_on_check": round(mae_v2, 4),
            "decision": decision,
        },
    }, params=p)
    print("tracking and monitoring written to reports/findings.yaml")


if __name__ == "__main__":
    main()
