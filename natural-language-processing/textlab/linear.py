"""A TF-IDF linear text classifier that runs on NumPy alone.

Models are stored as plain arrays instead of pickles, so loading one can never run code.
"""

from __future__ import annotations

import itertools
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from shared import softmax

_TOKEN = re.compile(r"[^\W_]+(?:'[^\W_]+)?")
_SPLIT_CONTRACTION = re.compile(r"\s+(n't|'\w+)\b")


# Words with a purely grammatical role. "Not", "no" and "but" stay, because they carry mood.
_GRAMMAR = frozenset(
    [
        "a",
        "an",
        "and",
        "the",
        "of",
        "to",
        "in",
        "on",
        "at",
        "by",
        "for",
        "with",
        "from",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "it",
        "its",
        "this",
        "that",
        "these",
        "those",
        "as",
        "i",
        "we",
        "you",
        "he",
        "she",
        "they",
        "his",
        "her",
        "their",
        "our",
        "your",
        "my",
        "us",
        "them",
        "there",
        "here",
        "or",
        "if",
        "so",
        "than",
        "then",
        "which",
        "who",
        "what",
        "when",
        "where",
    ]
)


def tokenise(text: str) -> list[str]:
    text = text.lower().replace("\u2019", "'")
    return _TOKEN.findall(_SPLIT_CONTRACTION.sub(r"\1", text))


def features(text: str) -> list[str]:
    """Meaningful words plus neighbouring pairs, so "not good" is its own feature."""
    words = tokenise(text)
    pairs = itertools.pairwise(words)
    return [w for w in words if w not in _GRAMMAR] + [
        f"{a} {b}" for a, b in pairs if a not in _GRAMMAR or b not in _GRAMMAR
    ]


@dataclass(frozen=True)
class LinearModel:
    labels: list[str]
    vocabulary: dict[str, int]
    idf: np.ndarray  # (features,)
    weights: np.ndarray  # (classes, features)
    bias: np.ndarray  # (classes,)

    def _vector(self, text: str) -> tuple[list[str], np.ndarray, np.ndarray]:
        counts = Counter(f for f in features(text) if f in self.vocabulary)
        names = list(counts)
        index = np.array([self.vocabulary[n] for n in names], dtype=np.int64)
        values = np.array([1 + np.log(counts[n]) for n in names]) * self.idf[index]
        norm = np.linalg.norm(values)
        return names, index, values / norm if norm else values

    def predict(self, text: str) -> np.ndarray:
        """Class probabilities in the order of ``labels``."""
        _, index, values = self._vector(text)
        return softmax(self.weights[:, index] @ values + self.bias)

    def explain(self, text: str, label: int) -> list[tuple[str, float]]:
        """How much every known word or pair pushed towards ``label``, largest effect first."""
        names, index, values = self._vector(text)
        others = np.delete(self.weights[:, index], label, axis=0).mean(axis=0)
        effect = (self.weights[label, index] - others) * values
        order = np.argsort(-np.abs(effect))
        return [(names[i], float(effect[i])) for i in order]

    def save(self, path: Path) -> None:
        np.savez_compressed(
            path,
            labels=np.frombuffer("\n".join(self.labels).encode(), np.uint8),
            vocabulary=np.frombuffer("\n".join(self.vocabulary).encode(), np.uint8),
            idf=self.idf.astype(np.float16),
            weights=self.weights.astype(np.float16),
            bias=self.bias.astype(np.float32),
        )

    @classmethod
    def load(cls, path: Path) -> LinearModel:
        with np.load(path, allow_pickle=False) as data:
            vocabulary = data["vocabulary"].tobytes().decode().split("\n")
            return cls(
                data["labels"].tobytes().decode().split("\n"),
                {name: i for i, name in enumerate(vocabulary)},
                data["idf"].astype(np.float64),
                data["weights"].astype(np.float64),
                data["bias"].astype(np.float64),
            )
