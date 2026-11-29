# MP170 — Pharmacy Daily Sales (Jaipur)

**Group ID:** G044  
**Problem ID:** MP170  
**Course:** SCSE3040 MLOps mini project  
**Faculty:** Avantika Saklani  Batch: 22

## Members

| Enrolment no. | Name |
|---|---|
| S24CSEU1338 | Vansh Gupta |
| S24CSEU1323 | Ronit Agrawal |
| S24CSEU1337 | Aman Pratap Singh |
| S24CSEU1312 | Krish Agrawal |

## The problem

The Jaipur Chemists' Association wants to predict `units_sold` (medicine units sold
per shop per day) so shops can order a day ahead. It is a regression problem,
measured with MAE.

## What is in this repository

| Path | What it is |
|---|---|
| `src/pharmacy/data.py` | Cleaning code (`clean_train`, `clean_later`) |
| `src/pharmacy/checks.py` | The seven data checks; writes `data_issues` into `reports/findings.yaml` |
| `src/pharmacy/train.py` | Trains v1 (3 MLflow runs), registers the best as version 1 with the alias `champion` |
| `src/pharmacy/monitor.py` | PSI drift, MAE per locality, retrains v2, applies the 5% promotion rule, predicts the holdout |
| `src/pharmacy/findings.py` | Helper that writes results into `reports/findings.yaml` |
| `params.yaml` | All settings (paths, seed, model settings, thresholds) |
| `app/main.py` | FastAPI service: `POST /predict` and `GET /health` |
| `app/logging_config.py` | JSON logging (one line per prediction, to stdout) |
| `tests/` | pytest tests, including `TestClient` tests for the API |
| `Dockerfile`, `.dockerignore` | Container image `mp170-api:1.0` |
| `.github/workflows/ci.yml` | GitHub Actions: runs pytest on every push |
| `k8s/` | Kubernetes Deployment `mp170-api` (2 replicas) and Service `mp170-svc` |
| `mlflow.db` | MLflow tracking database (runs and the model registry) |
| `models/model.joblib` | The champion model used by the API |
| `reports/findings.yaml` | The filled-in findings form |
| `predictions/holdout_predictions.csv` | Predictions for `holdout_features.csv` |
| `data/raw/*.dvc` | DVC pointers to `train.csv` and `later.csv` (the CSVs are not in git) |

## Results in short

- **Data problems found in `train.csv`:** a leaking column (`units_billed_in_gst_return`),
  a sentinel value (`temp_c` = 9999, 41 rows), 34 duplicate rows, and spelling variants
  in `shop_type` (3 true levels). No unit mix-up, stuck sensor or target typos.
- **v1:** Ridge regression, chosen by 5-fold cross-validated MAE (about 20.9 units).
- **Drift** (`train.csv` vs `later.csv`): `distance_to_hospital_km` moved the most.
  `New Town` is the worst-served locality.
- **Retraining:** v2 is about 15% better than v1 on the last 30% of `later.csv`,
  which passes the client's 5% rule, so v2 was promoted to `@champion`.

All numbers are computed by the code in `src/`; see `reports/findings.yaml`.

## How to run

```bash
python -m venv .venv
.venv/Scripts/Activate.ps1        # PowerShell (use: source .venv/bin/activate on Linux/Mac)
pip install -r requirements.txt
pip install dvc==3.67.1           # only needed to fetch the data (see below)
```

**Get the data.** `data/raw/train.csv` and `data/raw/later.csv` are tracked with DVC;
only their `.dvc` pointer files are in git. Put the original files from the project
zip in `data/raw/` (or run `dvc pull` if a DVC remote is configured). Never open
`train.csv` in Excel and save it: the hash would change.

**Pipeline** (run from the project root, with `src/` on the Python path):

```bash
export PYTHONPATH=src              # PowerShell: $env:PYTHONPATH = 'src'; cmd: set PYTHONPATH=src
python -m pharmacy.checks          # the seven data checks -> reports/findings.yaml
python -m pharmacy.train           # v1: 3 MLflow runs, register version 1 as @champion
python -m pharmacy.monitor         # drift, v2, promotion rule, holdout predictions
```

To start over, delete `mlflow.db` and the `mlruns/` folder first.

**Tests:**

```bash
pytest
```

**API:**

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
curl http://localhost:8000/health
```

**Docker and Kubernetes:**

```bash
docker build -t mp170-api:1.0 .
docker run -p 8000:8000 mp170-api:1.0
kubectl apply -f k8s/
```

## Results at a glance

### Population Stability Index (PSI) per Column

| Column | PSI | Status |
|---|---|---|
| `flu_cases_reported` | 0.0387 | Stable (< 0.10) |
| `temp_c` | 0.0226 | Stable (< 0.10) |
| `nearby_clinics` | 0.0523 | Stable (< 0.10) |
| `discount_pct` | 0.0454 | Stable (< 0.10) |
| `stock_lines` | 0.047 | Stable (< 0.10) |
| `distance_to_hospital_km` | 6.6404 | Significant Drift (> 0.25, most drifted) |

### Mean Absolute Error (MAE) by Locality

| Locality | MAE (units) | Note |
|---|---|---|
| Old Town | 42.6689 | Stable performance |
| New Town | 88.9814 | Worst-served group |
| Cantonment | 33.6669 | Best performance |

### Model Retraining Comparison & Decision

| Metric / Setting | Value |
|---|---|
| v1 MAE on check set | 48.947 |
| v2 MAE on check set | 41.5385 |
| Relative MAE improvement | 15.14% (threshold: $\ge 5\%$) |
| Decision | `promote` (champion version 2) |

## API example

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "flu_cases_reported": 120,
    "temp_c": 10.5,
    "nearby_clinics": 5,
    "discount_pct": 10.0,
    "stock_lines": 1500,
    "distance_to_hospital_km": 3.2,
    "shop_type": "chain",
    "locality": "Old Town"
  }'
```

Response:
```json
{
  "prediction": 459.8
}
```

## Documentation

- [Architecture Guide](docs/ARCHITECTURE.md)
- [Model Card](docs/MODEL_CARD.md)
- [API Reference](docs/API.md)
- [Monitoring & Operations Runbook](docs/MONITORING_RUNBOOK.md)

![CI](https://github.com/Ronit178693/Mlops-Project/actions/workflows/ci.yml/badge.svg)

