"""MP170 prediction service.

    GET  /health   -> {"status": "ok", ...}
    POST /predict  -> {"prediction": <units sold>}

Run locally from the project root:
    uvicorn app.main:app --host 0.0.0.0 --port 8000
"""

import os
import time
from functools import lru_cache
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from app.logging_config import get_logger

# models/model.joblib is the @champion pipeline saved by src/pharmacy/train.py.
# The path can be changed with the MODEL_PATH environment variable.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = Path(os.getenv("MODEL_PATH", PROJECT_ROOT / "models" / "model.joblib"))

# The 8 columns the model expects, in this order (the interface contract)
FEATURES = [
    "flu_cases_reported", "temp_c", "nearby_clinics", "discount_pct",
    "stock_lines", "distance_to_hospital_km", "shop_type", "locality",
]

logger = get_logger()
app = FastAPI(title="MP170 Pharmacy Daily Sales", version="1.0")


class PredictRequest(BaseModel):
    """The request body. A request that breaks any rule here gets status 422
    and never reaches the model."""

    model_config = ConfigDict(extra="forbid")   # exactly these fields, nothing extra

    flu_cases_reported: int = Field(..., ge=0, description="flu cases reported in the ward")
    # Client rule 2: temp_c below 2.5 is always a typing mistake
    temp_c: float = Field(..., ge=2.5, description="minimum temperature, deg C")
    nearby_clinics: int = Field(..., ge=0, description="clinics within 1 km")
    discount_pct: float = Field(..., ge=0, le=100, description="discount offered, percent")
    stock_lines: int = Field(..., ge=0, description="different products stocked")
    # Client rule 1: distance_to_hospital_km above 20 is impossible
    distance_to_hospital_km: float = Field(..., ge=0, le=20, description="km to nearest hospital")
    shop_type: Literal["chain", "independent", "hospital_store"]
    locality: Literal["Old Town", "New Town", "Cantonment"]


class PredictResponse(BaseModel):
    prediction: float   # predicted units sold for the day


@lru_cache(maxsize=1)
def get_model():
    """Load the model once, on the first request, and reuse it afterwards."""
    return joblib.load(MODEL_PATH)


@app.get("/health")
def health():
    """Used by the Kubernetes readiness and liveness probes."""
    if not MODEL_PATH.is_file():
        raise HTTPException(status_code=503, detail="model file unavailable")
    return {"status": "ok", "model_file_present": True}


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest, model=Depends(get_model)):
    start = time.perf_counter()
    row = pd.DataFrame([request.model_dump()], columns=FEATURES)
    # units sold can't be negative, so clip the model's output at 0
    prediction = max(0.0, float(model.predict(row)[0]))
    latency_ms = (time.perf_counter() - start) * 1000

    # One JSON line per prediction. The inputs are shop features, not personal data.
    logger.info("prediction", extra={
        "prediction": round(prediction, 2),
        "latency_ms": round(latency_ms, 2),
        "inputs": request.model_dump(),
    })
    return PredictResponse(prediction=round(prediction, 2))
