"""HTTP routes for training and using models on uploaded tables."""

from __future__ import annotations

import io
import secrets
import threading
from collections import OrderedDict
from enum import StrEnum

import joblib
import pandas as pd
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel, Field

from shared import InputError

from . import SAMPLES, Report, load_csv, predict, profile, train

router = APIRouter(prefix="/api/automl", tags=["machine-learning"])
API_MAX_ROWS = 10_000
Sample = StrEnum("Sample", {path.stem: path.stem for path in sorted(SAMPLES.glob("*.csv"))})

_models: OrderedDict[str, Report] = OrderedDict()
_models_lock = threading.Lock()
_training = threading.Semaphore(1)  # training uses every core, so runs take turns
KEEP_MODELS = 20


class PredictRequest(BaseModel):
    rows: list[dict[str, str | float | int | bool | None]] = Field(min_length=1, max_length=1000)


def _table(file: UploadFile | None, sample: Sample | None) -> pd.DataFrame:
    if file is not None:
        frame = load_csv(file.file.read())
    elif sample is not None:
        frame = load_csv((SAMPLES / f"{sample.value}.csv").read_bytes())
    else:
        raise InputError("Upload a CSV file or choose a sample table.")
    if len(frame) > API_MAX_ROWS:
        raise InputError(f"The web version handles at most {API_MAX_ROWS:,} rows. Use the command line for more.")
    return frame


def _find(model_id: str) -> Report:
    with _models_lock:
        if model_id not in _models:
            raise HTTPException(404, "That model has expired. Train it again.")
        _models.move_to_end(model_id)
        return _models[model_id]


@router.get("/samples")
def samples() -> dict:
    return {"samples": [s.value for s in Sample]}


@router.post("/profile")
def describe(file: UploadFile | None = File(None), sample: Sample | None = Form(None)) -> dict:
    frame = _table(file, sample)
    preview = frame.head(6).astype(object).where(frame.head(6).notna(), None)
    return {"rows": len(frame), "columns": profile(frame), "preview": preview.to_dict(orient="records")}


@router.post("/train")
def fit(target: str = Form(...), file: UploadFile | None = File(None), sample: Sample | None = Form(None)) -> dict:
    """Train on one table. The model stays in memory for a while so it can be used or downloaded."""
    frame = _table(file, sample)
    if not _training.acquire(timeout=60):
        raise HTTPException(503, "The server is busy training. Try again in a minute.")
    try:
        report = train(frame, target)
    finally:
        _training.release()
    model_id = secrets.token_urlsafe(16)
    with _models_lock:
        _models[model_id] = report
        while len(_models) > KEEP_MODELS:
            _models.popitem(last=False)
    example = frame[report.features].dropna()
    example = (example if len(example) else frame[report.features]).iloc[0]
    fields = [
        {
            "name": name,
            "number": bool(pd.api.types.is_numeric_dtype(frame[name])) and frame[name].dtype != bool,
            "example": None
            if pd.isna(example[name])
            else example[name].item()
            if hasattr(example[name], "item")
            else example[name],
            "options": sorted(map(str, frame[name].dropna().unique()))[:30] if frame[name].nunique() <= 30 else [],
        }
        for name in report.features
    ]
    body = {k: v for k, v in vars(report).items() if k != "model"}
    return {"model_id": model_id, "fields": fields, **body}


@router.post("/models/{model_id}/predict")
def use(model_id: str, request: PredictRequest) -> dict:
    report = _find(model_id)
    return {"predictions": predict(report.model, report.features, pd.DataFrame(request.rows))}


@router.get("/models/{model_id}/download")
def download(model_id: str) -> Response:
    """The fitted pipeline as a joblib file, for ``python -m automl predict``."""
    report = _find(model_id)
    buffer = io.BytesIO()
    joblib.dump({"model": report.model, "features": report.features, "target": report.target}, buffer)
    return Response(
        buffer.getvalue(),
        media_type="application/octet-stream",
        headers={"Content-Disposition": 'attachment; filename="model.joblib"'},
    )
