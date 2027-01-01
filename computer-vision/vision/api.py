"""HTTP routes for the vision effects."""

from __future__ import annotations

import time
from enum import StrEnum

import numpy as np
from fastapi import APIRouter, File, Form, UploadFile

from shared import data_url, read_image

from .effects import MODES

router = APIRouter(prefix="/api/vision", tags=["computer-vision"])
Mode = StrEnum("Mode", {name: name for name in MODES})


@router.get("/modes")
def modes() -> dict:
    return {"modes": [{"id": name, "title": title} for name, (title, _) in MODES.items()]}


@router.post("/apply")
def apply(image: UploadFile = File(...), mode: Mode = Form(Mode.objects)) -> dict:
    """Apply one mode to an uploaded picture. Pictures are processed in memory and never stored."""
    pixels = np.asarray(read_image(image.file.read()))
    started = time.perf_counter()
    result = MODES[mode.value][1](pixels)
    return {
        "image": data_url(result.image, "JPEG"),
        "findings": result.findings,
        "milliseconds": round((time.perf_counter() - started) * 1000),
    }
