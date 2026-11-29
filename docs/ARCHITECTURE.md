# Architecture

This document describes the end-to-end architecture of the MP170 Pharmacy Daily Sales prediction pipeline, from data ingestion to deployment and continuous monitoring.

## System Flowchart

```mermaid
flowchart TD
    subgraph DataIngestion["1. Data Ingestion & Validation"]
        DVC["DVC Data<br/>(data/raw/train.csv.dvc)"] --> CHECKS["Data Checks<br/>(src/pharmacy/checks.py)"]
        CHECKS --> FINDINGS1["Findings Report<br/>(reports/findings.yaml)"]
        CHECKS --> CLEANING["Data Cleaning<br/>(src/pharmacy/data.py)"]
    end

    subgraph TrainingPipeline["2. Training & Model Registry"]
        CLEANING --> TRAIN["Model Training<br/>(src/pharmacy/train.py)"]
        TRAIN --> MLFLOW["MLflow Tracking<br/>(3 Candidate Runs)"]
        MLFLOW --> REGISTRY["Model Registry<br/>(mp170-pharmacy-model)"]
        REGISTRY --> CHAMPION1["@champion Alias<br/>(v1 Model)"]
        CHAMPION1 --> ARTIFACT["Champion Model<br/>(models/model.joblib)"]
    end

    subgraph Deployment["3. Serving & Deployment"]
        ARTIFACT --> FASTAPI["FastAPI Service<br/>(app/main.py)"]
        FASTAPI --> DOCKER["Docker Image<br/>(mp170-api:1.0)"]
        DOCKER --> K8S["Kubernetes Deployment<br/>(mp170-api, 2 Replicas)"]
        K8S --> SVC["Kubernetes Service<br/>(mp170-svc: Port 80 -> 8000)"]
    end

    subgraph MonitoringPipeline["4. Monitoring & Retraining"]
        LATER["New Data<br/>(data/raw/later.csv)"] --> MONITOR["Monitoring & Retraining<br/>(src/pharmacy/monitor.py)"]
        MONITOR --> PSI["PSI Drift Analysis<br/>(10 Bins)"]
        MONITOR --> GROUP_MAE["Locality Evaluation<br/>(MAE by Locality)"]
        MONITOR --> RETRAIN["Retrain Candidate v2<br/>(Train + 70% Later)"]
        RETRAIN --> RULE["5% Promotion Rule<br/>(Evaluated on last 30% Later)"]
        RULE --> PROMOTE["Promote v2 to @champion<br/>(models/model.joblib updated)"]
        PROMOTE -.-> ARTIFACT
        RULE --> FINDINGS2["Updated Findings<br/>(reports/findings.yaml)"]
        PROMOTE --> HOLDOUT["Holdout Scoring<br/>(predictions/holdout_predictions.csv)"]
    end
```

## Module Overview

### `src/pharmacy/checks.py`
Inspects raw training data (`data/raw/train.csv`) across seven failure modes defined by the client: target leakage (`units_billed_in_gst_return`), unit mix-ups, sentinel replacement values (`temp_c == 9999`), duplicate records (34 duplicate rows), stuck sensor measurements, target typos, and spelling variants in categorical columns (`shop_type`). Outputs structured findings directly to `reports/findings.yaml`.

### `src/pharmacy/data.py`
Applies data cleaning and preprocessing transformations based on rules configured in `params.yaml`. Drops detected leaking columns and exact row duplicates, maps numerical sentinel codes to `NaN`, and standardizes categorical spelling variations to valid canonical category levels (`chain`, `independent`, `hospital_store`). Exposes cleaned DataFrames for training and evaluation.

### `src/pharmacy/train.py`
Executes training across candidate model architectures specified in `params.yaml` (Ridge, RandomForestRegressor, and GradientBoostingRegressor) embedded in a scikit-learn preprocessing `Pipeline` with median/mode imputation, standard scaling, and one-hot encoding. Tracks training runs in MLflow (`mlflow.db`), records 5-fold cross-validation MAE, registers the top-performing model in the MLflow Model Registry, sets the `@champion` alias, and exports the serialized model to `models/model.joblib`.

### `src/pharmacy/monitor.py`
Orchestrates monitoring, drift detection, and retraining on incoming operational data (`data/raw/later.csv`). Computes the Population Stability Index (PSI across 10 decile bins) for each numeric feature to pinpoint distributional drift and computes MAE grouped by locality to detect subgroup performance degradation. Partitions `later.csv` chronologically (first 70% joined with cleaned training data to train v2, final 30% held out for evaluation). Applies the client's 5% MAE improvement threshold to determine promotion, reassigns the `@champion` registry alias upon passing, updates `models/model.joblib`, and generates `predictions/holdout_predictions.csv` for final grading.

### `src/pharmacy/findings.py`
Provides thread-safe atomic reading and writing helpers for `reports/findings.yaml`. Merges new structured metadata into the findings dictionary and safely converts numpy scalars and arrays to native Python types for YAML serialization.

### `app/main.py`
Implements the high-performance asynchronous REST API using FastAPI. Exposes `GET /health` with model presence checks and version metadata for Kubernetes readiness and liveness probes, `GET /model-info` for introspection of the loaded pipeline, and `POST /predict` enforcing strict schema validation (8 required features, rejecting `distance_to_hospital_km > 20` and `temp_c < 2.5` with HTTP 422). Includes request-ID tracing and centralized exception handling.

### `app/logging_config.py`
Configures structured JSON logging written directly to `stdout`. Formats each log record as a single JSON object containing UTC timestamp, log level, logger name, message, latency, prediction value, and custom contextual attributes. Writing directly to standard output allows container engines (`docker logs`) and Kubernetes logging aggregators (`kubectl logs`) to ingest records without local disk I/O.

### Deployment & Infrastructure (Docker & Kubernetes)
The service is packaged into a minimal container image (`mp170-api:1.0`) based on `python:3.12-slim`, running under a dedicated non-root user (`appuser`, UID 10001) with internal container health checking. Production deployment manifests in `k8s/` declare a Kubernetes Deployment (`mp170-api`) running 2 replicas with tuned readiness and liveness HTTP probes against `/health`, coupled with a Kubernetes Service (`mp170-svc`) load balancing traffic from cluster port 80 to container port 8000.
