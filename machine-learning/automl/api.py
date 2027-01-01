"""HTTP routes for training and using models on uploaded tables.

Training is repeatable, so the server does not need to remember a model: the browser
sends the table again and the same model comes back. A small cache makes that fast.
"""

from __future__ import annotations

import hashlib
import io
import json
import threading
from collections import OrderedDict
from collections.abc import Iterator
from enum import StrEnum

import joblib
import pandas as pd
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse

from shared import InputError

from . import SAMPLES, Report, load_csv, predict, profile, train

router = APIRouter(prefix="/api/automl", tags=["machine-learning"])
API_MAX_ROWS, MAX_PREDICTIONS, KEEP_MODELS = 10_000, 1000, 8
Sample = StrEnum("Sample", {path.stem: path.stem for path in sorted(SAMPLES.glob("*.csv"))})

_models: OrderedDict[str, Report] = OrderedDict()
_training = threading.Lock()  # training uses every core, so runs take turns


def _payload(file: UploadFile | None, sample: Sample | None) -> bytes:
    if file is not None:
        return file.file.read()
    if sample is not None:
        return (SAMPLES / f"{sample.value}.csv").read_bytes()
    raise InputError("Upload a CSV file or choose a sample table.")


def _table(payload: bytes) -> pd.DataFrame:
    frame = load_csv(payload)
    if len(frame) > API_MAX_ROWS:
        raise InputError(f"The web version handles at most {API_MAX_ROWS:,} rows. Use the command line for more.")
    return frame


def _report(payload: bytes, frame: pd.DataFrame, target: str) -> Report:
    key = hashlib.sha256(target.encode() + b"\0" + payload).hexdigest()
    if not _training.acquire(timeout=90):
        raise HTTPException(503, "The server is busy training. Try again in a minute.")
    try:
        report = _models.pop(key, None) or train(frame, target)
        _models[key] = report
        while len(_models) > KEEP_MODELS:
            _models.popitem(last=False)
        return report
    finally:
        _training.release()


@router.get("/samples")
def samples() -> dict:
    return {"samples": [s.value for s in Sample]}


@router.post("/profile")
def describe(file: UploadFile | None = File(None), sample: Sample | None = Form(None)) -> dict:
    frame = _table(_payload(file, sample))
    preview = frame.head(6).astype(object).where(frame.head(6).notna(), None)
    return {"rows": len(frame), "columns": profile(frame), "preview": preview.to_dict(orient="records")}


def _field(column: pd.Series, example: object) -> dict:
    number = bool(pd.api.types.is_numeric_dtype(column)) and column.dtype != bool
    if pd.isna(example):
        example = None
    elif hasattr(example, "item"):
        example = example.item()
    return {
        "name": column.name,
        "number": number,
        "example": example,
        "options": sorted(map(str, column.dropna().unique())) if column.nunique() <= 30 else [],
    }


@router.post("/train")
def fit(target: str = Form(...), file: UploadFile | None = File(None), sample: Sample | None = Form(None)) -> dict:
    """Compare three models on one table and report how the best one does on unseen rows."""
    payload = _payload(file, sample)
    frame = _table(payload)
    report = _report(payload, frame, target)
    complete = frame[report.features].dropna()
    example = (complete if len(complete) else frame[report.features]).iloc[0]
    body = {k: v for k, v in vars(report).items() if k != "model"}
    return {"fields": [_field(frame[name], example[name]) for name in report.features], **body}


@router.post("/predict")
def use(
    target: str = Form(...),
    rows: str = Form(..., max_length=500_000, description="A JSON list with one object per row"),
    file: UploadFile | None = File(None),
    sample: Sample | None = Form(None),
) -> dict:
    """Predict new rows with the best model for this table."""
    try:
        values = json.loads(rows)
    except ValueError as error:
        raise InputError("rows must be a JSON list.") from error
    if not isinstance(values, list) or not 1 <= len(values) <= MAX_PREDICTIONS:
        raise InputError(f"rows must be a list with 1 to {MAX_PREDICTIONS} entries.")
    if not all(isinstance(r, dict) and not any(isinstance(v, (dict, list)) for v in r.values()) for r in values):
        raise InputError("Every row must be an object with plain values.")
    payload = _payload(file, sample)
    report = _report(payload, _table(payload), target)
    return {"predictions": predict(report.model, report.features, pd.DataFrame(values))}


@router.post("/download")
def download(
    target: str = Form(...), file: UploadFile | None = File(None), sample: Sample | None = Form(None)
) -> StreamingResponse:
    """The fitted pipeline as a joblib file, for ``python -m automl predict``."""
    payload = _payload(file, sample)
    report = _report(payload, _table(payload), target)
    buffer = io.BytesIO()
    joblib.dump({"model": report.model, "features": report.features, "target": report.target}, buffer, compress=3)
    content = buffer.getvalue()

    def chunks() -> Iterator[bytes]:
        for start in range(0, len(content), 1 << 18):
            yield content[start : start + (1 << 18)]

    return StreamingResponse(
        chunks(),
        media_type="application/octet-stream",
        headers={"Content-Disposition": 'attachment; filename="model.joblib"'},
    )
