"""Sentiment, topics, named entities, summaries and keywords for English text."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache, lru_cache
from pathlib import Path

from .linear import LinearModel, tokenise
from .summarise import keywords, summarise

ARTIFACTS = Path(__file__).parent / "artifacts"
MAX_CHARACTERS = 20_000

__all__ = ["Analysis", "classify", "entities", "keywords", "summarise", "tokenise"]


@dataclass(frozen=True)
class Analysis:
    label: str
    scores: dict[str, float]
    reasons: list[tuple[str, float]]


@cache
def _model(name: str) -> LinearModel:
    return LinearModel.load(ARTIFACTS / f"{name}.npz")


def classify(text: str, model: str = "sentiment") -> Analysis:
    """Classify text with the ``sentiment`` or ``topics`` model.

    Sentiment within ten points of an even split is reported as "mixed".
    Text without a single known word gets the label "unknown".
    """
    network = _model(model)
    probabilities = network.predict(text)
    winner = int(probabilities.argmax())
    reasons = network.explain(text, winner)
    label = network.labels[winner]
    if not reasons:
        label = "unknown"
    elif model == "sentiment" and probabilities[winner] < 0.6:
        label = "mixed"
    scores = {name: float(p) for name, p in zip(network.labels, probabilities, strict=True)}
    return Analysis(label, scores, reasons[:12])


@lru_cache(maxsize=1)
def _spacy():
    import spacy

    return spacy.load("en_core_web_sm", exclude=["lemmatizer", "parser", "attribute_ruler", "tagger"])


def entities(text: str) -> list[dict]:
    """Find people, places, organisations, dates and amounts with spaCy."""
    return [{"text": e.text, "label": e.label_, "start": e.start_char, "end": e.end_char} for e in _spacy()(text).ents]
