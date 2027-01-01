"""A small language model built and trained from scratch, served with ONNX Runtime."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from shared import InputError, onnx_session, softmax

from .bpe import Tokenizer

ARTIFACTS = Path(__file__).parent / "artifacts"
CONTEXT = 128
MAX_NEW_TOKENS = 300


@dataclass(frozen=True)
class Token:
    id: int
    text: str
    probability: float
    alternatives: list[tuple[str, float]]


@lru_cache(maxsize=1)
def tokenizer() -> Tokenizer:
    return Tokenizer.load(ARTIFACTS / "tokenizer.json")


def next_distribution(ids: list[int]) -> np.ndarray:
    """Logits for the token that follows ``ids``; only the last 128 tokens are used."""
    window = np.asarray([ids[-CONTEXT:]], dtype=np.int64)
    return onnx_session(ARTIFACTS / "tinygpt.onnx").run(None, {"ids": window})[0][0]


def filtered(logits: np.ndarray, temperature: float, top_k: int, top_p: float) -> np.ndarray:
    """Apply temperature, then keep the ``top_k`` tokens inside the ``top_p`` nucleus."""
    if temperature <= 0:
        chosen = np.zeros_like(logits)
        chosen[logits.argmax()] = 1.0
        return chosen
    probabilities = softmax(logits.astype(np.float64) / temperature)
    order = np.argsort(-probabilities)
    cumulative = np.cumsum(probabilities[order])
    keep = int(np.searchsorted(cumulative, top_p)) + 1
    if top_k:
        keep = min(keep, top_k)
    result = np.zeros_like(probabilities)
    result[order[:keep]] = probabilities[order[:keep]]
    return result / result.sum()


def generate(
    prompt: str,
    max_new_tokens: int = 120,
    temperature: float = 0.8,
    top_k: int = 50,
    top_p: float = 0.95,
    seed: int | None = None,
) -> Iterator[Token]:
    """Yield tokens one at a time, each with the alternatives the model considered."""
    if not 1 <= max_new_tokens <= MAX_NEW_TOKENS:
        raise InputError(f"max_new_tokens must be between 1 and {MAX_NEW_TOKENS}")
    if not 0 <= temperature <= 2 or not 0 < top_p <= 1 or top_k < 0:
        raise InputError("temperature must be 0-2, top_p above 0 and at most 1, top_k 0 or more")
    codec = tokenizer()
    ids = codec.encode(prompt) or codec.encode("\n")
    rng = np.random.default_rng(seed)
    return _stream(codec, ids, rng, max_new_tokens, temperature, top_k, top_p)


def _stream(codec, ids, rng, max_new_tokens, temperature, top_k, top_p) -> Iterator[Token]:
    for _ in range(max_new_tokens):
        logits = next_distribution(ids)
        probabilities = filtered(logits, temperature, top_k, top_p)
        choice = int(rng.choice(len(probabilities), p=probabilities))
        plain = softmax(logits)
        best = np.argsort(-plain)[:5]
        ids.append(choice)
        yield Token(
            choice,
            codec.token_text(choice),
            float(plain[choice]),
            [(codec.token_text(int(i)), float(plain[i])) for i in best],
        )
