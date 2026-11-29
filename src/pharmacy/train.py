"""Train model v1 with MLflow tracking and register the best run.

Run from the project root (where params.yaml is):
    python -m pharmacy.train            (with src/ on PYTHONPATH)

What it does:
  1. Cleans train.csv and later.csv (data.py).
  2. One MLflow run per model in params.yaml. Each run logs data_sha256,
     the model settings, mae_cv (5-fold on train) and mae_later (on later.csv).
  3. The run with the lowest mae_cv is registered as version 1, gets the
     alias "champion", and is saved to models/model.joblib for the API.
"""

import hashlib

import joblib
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from pharmacy import load_params, project_path
from pharmacy.data import feature_columns, load_clean_later, load_clean_train

# The model types params.yaml may ask for
MODEL_TYPES = {
    "Ridge": Ridge,
    "RandomForestRegressor": RandomForestRegressor,
    "GradientBoostingRegressor": GradientBoostingRegressor,
}


def data_sha256(path):
    """SHA-256 of the original train.csv bytes (proves which data we trained on)."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_pipeline(model_cfg, params):
    """One sklearn Pipeline: fill + scale numbers, fill + one-hot text, then the model.

    The imputing and encoding live INSIDE the pipeline, so the saved model takes
    the 8 raw input columns directly (this is the interface contract for the API).
    """
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),   # sentinel NaNs get the median
        ("scale", StandardScaler()),                    # needed for Ridge, harmless for trees
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),  # unseen category -> all zeros
    ])
    prep = ColumnTransformer([
        ("num", numeric, params["numeric_features"]),
        ("cat", categorical, params["categorical_features"]),
    ])
    model_params = dict(model_cfg["params"])
    if model_cfg["type"] != "Ridge":
        model_params["random_state"] = params["random_seed"]  # same trees every run
    model = MODEL_TYPES[model_cfg["type"]](**model_params)
    return Pipeline([("prep", prep), ("model", model)])


def log_model(pipeline, X_example):
    """Log the fitted pipeline to the current MLflow run and return its model URI."""
    try:
        info = mlflow.sklearn.log_model(pipeline, name="model", input_example=X_example.head(3))
    except Exception as err:  # MLflow 3.15+ may refuse "untrusted types": use cloudpickle
        if "untrusted" not in str(err).lower():
            raise
        info = mlflow.sklearn.log_model(pipeline, name="model", input_example=X_example.head(3),
                                        serialization_format="cloudpickle")
    return info.model_uri


def train_one_run(model_cfg, train, later, params, sha):
    """Train and log one model in its own MLflow run.

    Returns a dict with run_id, model_uri, mae_cv and the fitted pipeline.
    """
    features, target = feature_columns(params), params["target"]
    X, y = train[features], train[target]

    with mlflow.start_run(run_name=model_cfg["name"]) as run:
        pipeline = build_pipeline(model_cfg, params)

        # Cross-validated MAE on the cleaned training rows (this is how we choose v1)
        folds = KFold(n_splits=params["cv_folds"], shuffle=True, random_state=params["random_seed"])
        scores = cross_val_score(pipeline, X, y, cv=folds, scoring="neg_mean_absolute_error")
        mae_cv = float(-scores.mean())

        # Fit on all training rows, then check on later.csv (newer data)
        pipeline.fit(X, y)
        mae_later = float(mean_absolute_error(later[target], pipeline.predict(later[features])))

        mlflow.log_param("data_sha256", sha)
        mlflow.log_param("model_name", model_cfg["name"])
        mlflow.log_param("model_type", model_cfg["type"])
        mlflow.log_params(model_cfg["params"])
        mlflow.log_param("n_train_rows", len(train))
        mlflow.log_metric("mae_cv", mae_cv)
        mlflow.log_metric("mae_later", mae_later)
        model_uri = log_model(pipeline, X)

        print(f"  {model_cfg['name']:<18} mae_cv={mae_cv:7.2f}  mae_later={mae_later:7.2f}"
              f"  run={run.info.run_id}")
        return {"run_id": run.info.run_id, "model_uri": model_uri,
                "mae_cv": mae_cv, "pipeline": pipeline}


def register_champion(result, params):
    """Register the chosen run as a new model version and point @champion at it."""
    name = params["registered_model_name"]
    version = mlflow.register_model(result["model_uri"], name).version
    client = MlflowClient()
    client.set_model_version_tag(name, version, "run_id", result["run_id"])
    client.set_registered_model_alias(name, params["champion_alias"], version)
    return int(version)


def save_model(pipeline, params):
    """Save the champion pipeline to models/model.joblib (the API loads this file)."""
    path = project_path(params["paths"]["model"])
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, path)
    return path


def main():
    p = load_params()
    mlflow.set_tracking_uri(p["tracking_uri"])
    mlflow.set_experiment(p["experiment_name"])

    # v1 must become version 1, so don't train on top of an old registry
    if MlflowClient().search_model_versions(f"name='{p['registered_model_name']}'"):
        raise SystemExit("The model is already registered. To start over, delete mlflow.db "
                         "and the mlruns/ folder, then run this again.")

    sha = data_sha256(project_path(p["paths"]["train"]))
    train = load_clean_train(params=p)
    later = load_clean_later(params=p)
    print(f"Training on {len(train)} cleaned rows (data_sha256={sha[:12]}...)")

    results = [train_one_run(cfg, train, later, p, sha) for cfg in p["models"]]
    best = min(results, key=lambda r: r["mae_cv"])
    version = register_champion(best, p)
    path = save_model(best["pipeline"], p)

    print(f"\nexperiment_name:       {p['experiment_name']}")
    print(f"best_run_id:           {best['run_id']}  (mae_cv={best['mae_cv']:.2f})")
    print(f"registered_model_name: {p['registered_model_name']}")
    print(f"champion_version:      {version}")
    print(f"saved:                 {path.name}")


if __name__ == "__main__":
    main()
