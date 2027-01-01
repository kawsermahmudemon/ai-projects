"""HTTP routes for the digit recogniser."""

from __future__ import annotations

import json
from functools import lru_cache

import numpy as np
from fastapi import APIRouter, File, UploadFile

from shared import data_url, read_image

from . import ARTIFACTS, predict

router = APIRouter(prefix="/api/digits", tags=["digits"])


@lru_cache(maxsize=1)
def _metrics() -> dict:
    return json.loads((ARTIFACTS / "metrics.json").read_text())


@router.get("/metrics")
def metrics() -> dict:
    """Held-out accuracy, confusion matrix and training history."""
    return _metrics()


@router.post("/predict")
def recognise(image: UploadFile = File(...)) -> dict:
    """Recognise one digit in an uploaded drawing or photo."""
    result = predict(read_image(image.file.read(), mode="L"))
    peak = float(np.abs(result.evidence).max()) or 1.0
    return {
        "digit": result.digit,
        "probabilities": [round(float(p), 5) for p in result.probabilities],
        "evidence": np.round(result.evidence / peak, 3).tolist(),
        "network_input": data_url(result.network_input),
    }
