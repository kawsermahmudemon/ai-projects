"""HTTP routes for the image generator."""

from __future__ import annotations

import base64
import json
from functools import lru_cache

import numpy as np
from fastapi import APIRouter
from pydantic import BaseModel, Field

from . import ARTIFACTS, CLASSES, MAX_IMAGES, sample_steps

router = APIRouter(prefix="/api/genai", tags=["generative-ai"])
MAX_FRAMES = 12


class ImageRequest(BaseModel):
    label: int = Field(7, ge=0, lt=len(CLASSES))
    count: int = Field(8, ge=1, le=MAX_IMAGES)
    steps: int = Field(20, ge=2, le=50)
    guidance: float = Field(2.0, ge=1, le=8)
    seed: int = Field(0, ge=0, le=2**32 - 1)


@lru_cache(maxsize=1)
def _metrics() -> dict:
    return json.loads((ARTIFACTS / "metrics.json").read_text())


@router.get("/classes")
def classes() -> dict:
    return {"classes": CLASSES}


@router.get("/metrics")
def metrics() -> dict:
    return _metrics()


@router.post("/images")
def images(request: ImageRequest) -> dict:
    """Generate images. ``frames`` holds raw 28x28 greyscale snapshots of the path from noise."""
    history = list(sample_steps(**request.model_dump()))
    keep = np.unique(np.linspace(0, len(history) - 1, MAX_FRAMES).round().astype(int))
    frames = np.stack([history[i] for i in keep])
    return {
        "count": request.count,
        "size": 28,
        "frame_steps": keep.tolist(),
        "frames": [base64.b64encode(frame.tobytes()).decode() for frame in frames],
    }
