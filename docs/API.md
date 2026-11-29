# API Reference

The MP170 Pharmacy Daily Sales service exposes a REST API via FastAPI for real-time inference and Kubernetes health checking.

- **Base URL:** `http://localhost:8000` (Direct container/dev) or `http://<service-ip>:80` (Kubernetes Service)
- **Container Port:** `8000`

---

## Endpoints

### 1. `GET /health`

Used by Kubernetes readiness and liveness probes to verify API operational readiness.

- **Method:** `GET`
- **Response Format:** JSON
- **Success Status Code:** `200 OK`
- **Error Status Code:** `503 Service Unavailable` (if model file is missing or unreadable)

#### Response Schema
```json
{
  "status": "ok",
  "model_file_present": true,
  "version": "1.0.0"
}
```

#### Example cURL
```bash
curl -s http://localhost:8000/health
```

---

### 2. `POST /predict`

Computes the predicted daily units sold (`units_sold`) for a specific retail pharmacy configuration.

- **Method:** `POST`
- **Header:** `Content-Type: application/json`
- **Request Body:** JSON object containing exactly the 8 required features. Extra fields are rejected (`extra="forbid"`).

#### Request Fields

| Field | Type | Constraints | Description |
|---|---|---|---|
| `flu_cases_reported` | integer | `ge=0` | Flu cases reported in the local ward |
| `temp_c` | float | `ge=2.5` | Minimum temperature in °C (**Client Rule 2**) |
| `nearby_clinics` | integer | `ge=0` | Count of clinics within 1 km radius |
| `discount_pct` | float | `ge=0, le=100` | Discount offered in percentage |
| `stock_lines` | integer | `ge=0` | Number of distinct product lines stocked |
| `distance_to_hospital_km` | float | `ge=0, le=20` | Distance to nearest hospital in km (**Client Rule 1**) |
| `shop_type` | string | `chain`, `independent`, `hospital_store` | Pharmacy establishment type |
| `locality` | string | `Old Town`, `New Town`, `Cantonment` | Location sector |

#### Client Business Rules (Schema Enforced)
1. **Rule 1 (`distance_to_hospital_km`):** Distances strictly greater than `20.0` km are physically impossible in the service area. The schema enforces `le=20`. Requests exceeding 20 get HTTP `422 Unprocessable Entity`.
2. **Rule 2 (`temp_c`):** Temperatures strictly below `2.5` °C represent typographical input errors. The schema enforces `ge=2.5`. Requests below 2.5 get HTTP `422 Unprocessable Entity`.

---

## Examples

### Valid Prediction Request (HTTP 200)

#### Request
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

#### Response
```json
{
  "prediction": 459.8
}
```

---

### Validation Error: `temp_c` < 2.5 (HTTP 422)

Submitting a temperature below 2.5 violates Client Rule 2:

#### Request
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "flu_cases_reported": 120,
    "temp_c": 2.4,
    "nearby_clinics": 5,
    "discount_pct": 10.0,
    "stock_lines": 1500,
    "distance_to_hospital_km": 3.2,
    "shop_type": "chain",
    "locality": "Old Town"
  }'
```

#### Response
```json
{
  "detail": [
    {
      "type": "greater_than_equal",
      "loc": ["body", "temp_c"],
      "msg": "Input should be greater than or equal to 2.5",
      "input": 2.4,
      "ctx": {"ge": 2.5}
    }
  ]
}
```

---

### Validation Error: `distance_to_hospital_km` > 20 (HTTP 422)

Submitting a hospital distance exceeding 20 violates Client Rule 1:

#### Request
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "flu_cases_reported": 120,
    "temp_c": 10.5,
    "nearby_clinics": 5,
    "discount_pct": 10.0,
    "stock_lines": 1500,
    "distance_to_hospital_km": 20.5,
    "shop_type": "chain",
    "locality": "Old Town"
  }'
```

#### Response
```json
{
  "detail": [
    {
      "type": "less_than_equal",
      "loc": ["body", "distance_to_hospital_km"],
      "msg": "Input should be less than or equal to 20",
      "input": 20.5,
      "ctx": {"le": 20.0}
    }
  ]
}
```

---

## JSON Log Line Format

Every prediction request generates exactly one structured JSON line on `stdout` configured via `app/logging_config.py`. Container environments (`docker logs`, Kubernetes Fluentd/Promtail) ingest stdout without filesystem overhead.

#### Example Log Output
```json
{"time": "2026-11-29T10:15:02.123456+00:00", "level": "INFO", "logger": "mp170-api", "message": "prediction", "prediction": 459.8, "latency_ms": 3.24, "locality": "Old Town", "shop_type": "chain"}
```

#### Standard Log Attributes
- `time`: ISO-8601 UTC timestamp of the log event.
- `level`: Log severity (`INFO`, `WARNING`, `ERROR`).
- `logger`: Name of the logger component (`mp170-api`).
- `message`: Event description (`prediction`, `validation_failed`, or `internal_error`).
- `prediction`: Computed prediction scalar.
- `latency_ms`: Execution time in milliseconds.
- `locality`: Locality field from the incoming request.
- `shop_type`: Shop type category from the incoming request.
