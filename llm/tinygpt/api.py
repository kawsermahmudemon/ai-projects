"""HTTP routes for the language model."""

from __future__ import annotations

import json
from collections.abc import Iterator
from functools import lru_cache

from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from . import ARTIFACTS, MAX_NEW_TOKENS, generate, tokenizer

router = APIRouter(prefix="/api/llm", tags=["llm"])


class GenerateRequest(BaseModel):
    prompt: str = Field("ROMEO:", max_length=2000)
    max_new_tokens: int = Field(120, ge=1, le=MAX_NEW_TOKENS)
    temperature: float = Field(0.8, ge=0, le=2)
    top_k: int = Field(50, ge=0, le=1024)
    top_p: float = Field(0.95, gt=0, le=1)
    seed: int | None = Field(None, ge=0, le=2**32 - 1)


class TokenizeRequest(BaseModel):
    text: str = Field(max_length=5000)


@lru_cache(maxsize=1)
def _metrics() -> dict:
    return json.loads((ARTIFACTS / "metrics.json").read_text())


@router.get("/metrics")
def metrics() -> dict:
    return _metrics()


@router.post("/tokenize")
def tokenize(request: TokenizeRequest) -> dict:
    codec = tokenizer()
    ids = codec.encode(request.text)
    return {"ids": ids, "tokens": [codec.token_text(i) for i in ids], "bytes": len(request.text.encode())}


@router.post("/generate")
def write(request: GenerateRequest) -> StreamingResponse:
    """Stream one JSON object per line, one line per generated token."""
    tokens = generate(**request.model_dump())

    def lines() -> Iterator[str]:
        for token in tokens:
            yield (
                json.dumps(
                    {
                        "text": token.text,
                        "p": round(token.probability, 4),
                        "top": [[text, round(p, 4)] for text, p in token.alternatives],
                    }
                )
                + "\n"
            )

    return StreamingResponse(lines(), media_type="application/x-ndjson")
