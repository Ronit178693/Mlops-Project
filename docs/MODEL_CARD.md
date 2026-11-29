# Model Card: Jaipur Pharmacy Daily Sales Predictor (MP170)

## Intended Use

This model predicts daily medicine sales (`units_sold`) for individual retail pharmacies across Jaipur. Commissioned by the **Jaipur Chemists' Association**, the intended operational use is enabling pharmacy managers to place medicine replenishment orders one day in advance, mitigating stockouts and supply gaps during peak flu season.

- **Primary Users:** Pharmacy store managers and procurement coordinators in Jaipur.
- **Out of Scope:** Long-term seasonal inventory forecasting across multiple months or direct clinical demand forecasting for hospital inpatient wards.

## Target Variable

- **Target:** `units_sold` (medicine units sold per shop per day).
- **Type:** Continuous numeric count (regression problem).
- **Evaluation Metric:** Mean Absolute Error (MAE), expressing the average prediction error directly in units sold.

## Input Features (8 Contract Features)

The model accepts exactly 8 features as defined in `PROBLEM.md` and `params.yaml`:

| Feature Name | Type | Unit | Description |
|---|---|---|---|
| `flu_cases_reported` | integer | count | Flu cases reported in the ward |
| `temp_c` | float | deg C | Minimum daily temperature (must be $\ge 2.5$) |
| `nearby_clinics` | integer | count | Clinics within 1 km radius ($\ge 0$) |
| `discount_pct` | float | percent | Discount offered by the pharmacy ($0 - 100$) |
| `stock_lines` | integer | count | Number of distinct products stocked ($\ge 0$) |
| `distance_to_hospital_km` | float | km | Distance to the nearest hospital ($\le 20.0$) |
| `shop_type` | string | category | Type of establishment (`chain`, `independent`, `hospital_store`) |
| `locality` | string | category | Geographic sector (`Old Town`, `New Town`, `Cantonment`) |

## Training Data & Cleaning Rules

The initial dataset (`data/raw/train.csv`) spans approximately 1,000 raw operational records from January to June 2026. The automated diagnostic checks in `src/pharmacy/checks.py` identified four critical data issues, resolved by `src/pharmacy/data.py`:

1. **Target Leakage:** The column `units_billed_in_gst_return` showed near-perfect correlation ($\ge 0.95$) with `units_sold` and was absent from holdout features. It was dropped from the training schema.
2. **Sentinel Replacement:** Values of `9999` in `temp_c` occurred 41 times (exceeding the detection threshold of 5). These were converted to `NaN` and imputed with the median in the preprocessing pipeline.
3. **Duplicate Rows:** 34 exact duplicate rows were detected and removed.
4. **Spelling Variants:** Free-text entries in `shop_type` were normalized to the 3 true categorical levels (`chain`, `independent`, `hospital_store`).
5. **Clean Checks:** No unit mix-ups, stuck sensors, or target typos were found.

Operational data arriving later (`data/raw/later.csv`, 300 records from July and August 2026) was used for drift monitoring and candidate v2 model retraining.

## Model Candidates & Selection

Candidate models evaluated during cross-validation (configured in `params.yaml`):

1. **Ridge Regression:** `alpha: 1.0`
2. **RandomForestRegressor:** `n_estimators: 300, max_depth: 12, min_samples_leaf: 2`
3. **GradientBoostingRegressor:** `n_estimators: 300, learning_rate: 0.05, max_depth: 3`

Each architecture was trained within a scikit-learn `Pipeline` utilizing median numerical imputation, standard scaling, and one-hot encoding for categorical variables.

- **Selection Metric:** 5-fold cross-validation MAE (`cv_folds: 5`).
- **Initial Champion (v1):** Ridge Regression was selected as the best initial model (`best_run_id: 73b0feb3790c4f9b92632f0e9b4cf7f8`) and registered as version 1 with alias `@champion`.

## Retraining & Promotion Decision (v1 vs v2)

When `data/raw/later.csv` arrived, the operational dataset was sorted chronologically:
- **Retraining Split:** First 70% joined with cleaned `train.csv` to train model v2.
- **Evaluation Split (Check Set):** Last 30% of `later.csv` held out to compare v1 and v2.

Performance on the check set (from `reports/findings.yaml`):
- **v1 MAE on check set:** `48.947` units
- **v2 MAE on check set:** `41.5385` units
- **Relative Improvement:** $15.14\%$ reduction in MAE (well exceeding the client's $5\%$ minimum threshold, `promote_min_improvement: 0.05`).
- **Decision:** `promote`. Model v2 was promoted to `@champion` (registered model version 2).

## Known Weaknesses & Monitoring Findings

1. **Subgroup Disparity (Locality):**
   - Cantonment MAE: `33.6669`
   - Old Town MAE: `42.6689`
   - **New Town MAE:** `88.9814`
   *New Town* is significantly worse-served than other localities, showing more than double the prediction error of Old Town and Cantonment.
2. **Covariate Shift:**
   - Feature Population Stability Index (PSI) between `train.csv` and `later.csv`:
     - `flu_cases_reported`: `0.0387`
     - `temp_c`: `0.0226`
     - `nearby_clinics`: `0.0523`
     - `discount_pct`: `0.0454`
     - `stock_lines`: `0.047`
     - **`distance_to_hospital_km`:** `6.6404` (severe drift, most drifted feature)

## Limitations & Safeguards

- **Never Use `units_billed_in_gst_return`:** This column represents post-facto tax filing records not available at daily inference time.
- **Drift Retraining Trigger:** When any feature's PSI exceeds `0.25` (as observed with `distance_to_hospital_km`), feature distributions have shifted significantly and scheduled retraining is required.
- **Input Boundaries:** Predictions must be guarded against invalid inputs (`temp_c < 2.5` or `distance_to_hospital_km > 20`), which are rejected at the API layer.
