# Monitoring & Operations Runbook

This runbook covers operational monitoring, Population Stability Index (PSI) interpretation, the 5% promotion rule, complete pipeline re-execution, and champion model rollback procedures.

---

## 1. Population Stability Index (PSI) Interpretation

The pipeline computes the Population Stability Index (`psi()`) across 10 quantile bins between the baseline training distribution (`train.csv`) and operational production data (`later.csv`).

The standard operational thresholds applied are:

| PSI Range | Status | Operational Meaning & Recommended Action |
|---|---|---|
| $\text{PSI} < 0.10$ | **Stable** | Negligible distributional shift. The model remains calibrated; no action required. |
| $0.10 \le \text{PSI} \le 0.25$ | **Moderate Drift** | Noticeable shift in feature distribution. Flag for observation; monitor prediction residuals. |
| $\text{PSI} > 0.25$ | **Significant Drift** | Severe covariate shift. The feature distribution has drifted materially; trigger immediate retraining. |

### Jaipur Operational Baseline Findings
According to `reports/findings.yaml`:
- `flu_cases_reported`: `0.0387` (Stable)
- `temp_c`: `0.0226` (Stable)
- `nearby_clinics`: `0.0523` (Stable)
- `discount_pct`: `0.0454` (Stable)
- `stock_lines`: `0.0470` (Stable)
- **`distance_to_hospital_km`:** `6.6404` (**Significant Drift / Most Drifted Feature**)

Because `distance_to_hospital_km` exceeded $0.25$, model retraining was triggered.

---

## 2. The 5% Promotion Rule

When operational data (`later.csv`) arrives, candidate model **v2** is evaluated under the client's automated promotion protocol:

1. **Chronological Splitting:** `later.csv` is sorted strictly by date.
   - **Retraining Split:** The first 70% of rows (`retrain_fraction: 0.7`) are combined with cleaned `train.csv` to train candidate model v2.
   - **Held-Out Check Set:** The remaining 30% of rows represent unseen operational data used to benchmark performance.
2. **Evaluation Metric:** Both incumbent model **v1** and candidate **v2** are evaluated on the 30% check set using Mean Absolute Error (MAE).
3. **Promotion Condition:** Candidate v2 is promoted to `@champion` if and only if its MAE improves upon v1 by at least 5%:
   $$\frac{\text{MAE}_{v1} - \text{MAE}_{v2}}{\text{MAE}_{v1}} \ge 0.05$$
4. **Historical Outcome:**
   - $\text{MAE}_{v1\text{ (check)}} = 48.9470$
   - $\text{MAE}_{v2\text{ (check)}} = 41.5385$
   - Relative Improvement: $\frac{48.9470 - 41.5385}{48.9470} = 15.14\%$ ($> 5.0\%$)
   - Decision: **`promote`** (v2 promoted to `@champion` alias in the MLflow Model Registry).

---

## 3. How to Re-Run the Pipeline from Scratch

To perform a clean execution of the entire training, verification, and monitoring pipeline:

### Step 1: Clean Artifacts
Remove existing MLflow runs, SQLite tracking databases, and old models:
```bash
# In Bash:
rm -rf mlflow.db mlruns/ models/model.joblib

# In PowerShell:
Remove-Item -Force -Recurse -ErrorAction SilentlyContinue mlflow.db, mlruns, models/model.joblib
```

### Step 2: Set Environment & Dependencies
Ensure Python 3.12 is active and dependencies are installed:
```bash
python -m venv .venv
# Activate:
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

### Step 3: Execute Pipeline Modules in Order
Set `src` on the Python path and execute each stage:

```bash
# Set PYTHONPATH
# Linux/macOS: export PYTHONPATH=src
# Windows PowerShell: $env:PYTHONPATH = "src"

# 1. Run Data Diagnostic Checks (generates reports/findings.yaml)
python -m pharmacy.checks

# 2. Train v1 Candidates & Register Champion
python -m pharmacy.train

# 3. Monitor Drift, Retrain v2, Apply Promotion Rule & Score Holdout
python -m pharmacy.monitor
```

---

## 4. How to Roll Back to Model v1

> [!WARNING]
> **Operational Procedure Only — Do Not Execute Unprompted.**
> Follow these steps if model v2 exhibits unpredicted production regressions and the operational deployment must be reverted to model v1.

### Step 1: Reassign the `@champion` Alias in MLflow
Use `MlflowClient` to point the `@champion` alias back to registered model version `1`:

```python
import mlflow
from mlflow.tracking import MlflowClient
from pharmacy import load_params

params = load_params()
mlflow.set_tracking_uri(params["tracking_uri"])
client = MlflowClient()

# Set champion alias back to version 1
client.set_registered_model_alias(
    name=params["registered_model_name"],
    alias="champion",
    version="1",
)
print("Alias @champion successfully reverted to version 1.")
```

### Step 2: Overwrite the Deployment Artifact
Reload version 1 directly from the MLflow artifact store and save it to `models/model.joblib`:

```python
import joblib
import mlflow.sklearn

model_v1 = mlflow.sklearn.load_model("models:/mp170-pharmacy-model/1")
joblib.dump(model_v1, "models/model.joblib")
print("models/model.joblib replaced with version 1 model artifact.")
```

### Step 3: Trigger Rolling Pod Restart in Kubernetes
Trigger a rolling deployment restart so all running replicas reload the reverted artifact:

```bash
kubectl rollout restart deployment/mp170-api
kubectl rollout status deployment/mp170-api
```
