"""HTTP routes for text analysis."""

from __future__ import annotations

import json
from functools import lru_cache

from fastapi import APIRouter
from pydantic import BaseModel, Field, field_validator

from . import ARTIFACTS, MAX_CHARACTERS, classify, entities, keywords, summarise

router = APIRouter(prefix="/api/nlp", tags=["nlp"])


class TextRequest(BaseModel):
    text: str = Field(max_length=MAX_CHARACTERS)

    @field_validator("text")
    @classmethod
    def not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("write some text first")
        return value


class SummaryRequest(TextRequest):
    sentences: int = Field(3, ge=1, le=10)


@lru_cache(maxsize=1)
def _metrics() -> dict:
    return json.loads((ARTIFACTS / "metrics.json").read_text())


@router.get("/metrics")
def metrics() -> dict:
    return _metrics()


def _classified(text: str, model: str) -> dict:
    result = classify(text, model)
    return {
        "label": result.label,
        "scores": {name: round(value, 4) for name, value in result.scores.items()},
        "reasons": [{"text": word, "effect": round(effect, 4)} for word, effect in result.reasons],
    }


@router.post("/analyse")
def analyse(request: TextRequest) -> dict:
    """Sentiment, topic, entities and keywords in one call."""
    return {
        "sentiment": _classified(request.text, "sentiment"),
        "topic": _classified(request.text, "topics"),
        "entities": entities(request.text),
        "keywords": [{"text": w, "score": round(s, 4)} for w, s in keywords(request.text)],
    }


@router.post("/summary")
def summary(request: SummaryRequest) -> dict:
    chosen = summarise(request.text, request.sentences)
    return {"sentences": [{"position": i, "text": sentence} for i, sentence in chosen]}
