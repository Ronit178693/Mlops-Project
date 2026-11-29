"""MP170 prediction service.

    GET  /health      -> {"status": "ok", "model_file_present": True, "version": ...}
    POST /predict     -> {"prediction": <units sold>}
    GET  /model-info  -> {"model_class": ..., "features": [...], "app_version": ...}

Run locally from the project root:
    uvicorn app.main:app --host 0.0.0.0 --port 8000
"""

import math
import os
import time
import uuid
from functools import lru_cache
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exception_handlers import (
    http_exception_handler,
    request_validation_exception_handler,
)
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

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

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "flu_cases_reported": 120,
                "temp_c": 10.5,
                "nearby_clinics": 5,
                "discount_pct": 10.0,
                "stock_lines": 1500,
                "distance_to_hospital_km": 3.2,
                "shop_type": "chain",
                "locality": "Old Town",
            }
        },
    )

    flu_cases_reported: int = Field(..., ge=0, description="flu cases reported in the ward")
    # Client rule 2: temp_c below 2.5 is always a typing mistake
    temp_c: float = Field(..., ge=2.5, allow_inf_nan=False, description="minimum temperature, deg C")
    nearby_clinics: int = Field(..., ge=0, description="clinics within 1 km")
    discount_pct: float = Field(..., ge=0, le=100, allow_inf_nan=False, description="discount offered, percent")
    stock_lines: int = Field(..., ge=0, description="different products stocked")
    # Client rule 1: distance_to_hospital_km above 20 is impossible
    distance_to_hospital_km: float = Field(..., ge=0, le=20, allow_inf_nan=False, description="km to nearest hospital")
    shop_type: Literal["chain", "independent", "hospital_store"]
    locality: Literal["Old Town", "New Town", "Cantonment"]


class PredictResponse(BaseModel):
    prediction: float   # predicted units sold for the day


@app.middleware("http")
async def request_id_middleware(request: Request, call_next):
    request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    return response


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    fields = [str(err.get("loc", ["unknown"])[-1]) for err in exc.errors()]
    logger.warning("validation_failed", extra={
        "path": request.url.path,
        "fields": fields,
    })
    try:
        return await request_validation_exception_handler(request, exc)
    except ValueError:
        # Non-finite floats (inf/nan) in raw request cause Starlette's JSONResponse to fail
        sanitized_errors = []
        for err in exc.errors():
            err_dict = dict(err)
            inp = err_dict.get("input")
            if isinstance(inp, float) and not math.isfinite(inp):
                err_dict["input"] = str(inp)
            sanitized_errors.append(err_dict)
        return JSONResponse(status_code=422, content={"detail": sanitized_errors})


@app.exception_handler(Exception)
async def generic_exception_handler(request: Request, exc: Exception):
    if isinstance(exc, (HTTPException, StarletteHTTPException)):
        return await http_exception_handler(request, exc)
    logger.error("internal_error", exc_info=exc, extra={"path": request.url.path})
    return JSONResponse(status_code=500, content={"detail": "internal error"})


@lru_cache(maxsize=1)
def get_model():
    """Load the model once, on the first request, and reuse it afterwards."""
    if not MODEL_PATH.is_file():
        raise HTTPException(status_code=503, detail="model file unavailable")
    try:
        return joblib.load(MODEL_PATH)
    except Exception:
        raise HTTPException(status_code=503, detail="model cannot be loaded")


@app.get("/health")
def health():
    """Used by the Kubernetes readiness and liveness probes."""
    if not MODEL_PATH.is_file():
        raise HTTPException(status_code=503, detail="model file unavailable")
    return {"status": "ok", "model_file_present": True, "version": app.version}


@app.get("/model-info")
def model_info(model=Depends(get_model)):
    try:
        if hasattr(model, "steps") and model.steps:
            model_class = model.steps[-1][1].__class__.__name__
        else:
            model_class = model.__class__.__name__
        return {
            "model_class": model_class,
            "features": FEATURES,
            "app_version": app.version,
        }
    except Exception:
        raise HTTPException(status_code=503, detail="model cannot be loaded")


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
