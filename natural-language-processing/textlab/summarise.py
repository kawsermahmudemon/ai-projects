"""Extractive summaries and keywords with TextRank, using no pretrained model."""

from __future__ import annotations

import re
from collections import Counter

import numpy as np

from shared import InputError

from .linear import tokenise

STOPWORDS = frozenset(
    [
        "a",
        "about",
        "above",
        "after",
        "again",
        "all",
        "also",
        "am",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "because",
        "been",
        "before",
        "being",
        "below",
        "between",
        "both",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "doing",
        "down",
        "during",
        "each",
        "few",
        "for",
        "from",
        "further",
        "had",
        "has",
        "have",
        "having",
        "he",
        "her",
        "here",
        "hers",
        "him",
        "his",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "itself",
        "just",
        "may",
        "me",
        "might",
        "more",
        "most",
        "must",
        "my",
        "no",
        "nor",
        "not",
        "now",
        "of",
        "off",
        "on",
        "once",
        "one",
        "only",
        "or",
        "other",
        "our",
        "out",
        "over",
        "own",
        "said",
        "same",
        "she",
        "should",
        "so",
        "some",
        "such",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "to",
        "too",
        "under",
        "until",
        "up",
        "us",
        "very",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "whom",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
    ]
)
_ABBREVIATIONS = re.compile(
    r"\b(?:mr|mrs|ms|dr|prof|sr|jr|st|vs|etc|inc|ltd|co|no|e\.g|i\.e|u\.s|u\.k|[a-z])\.$", re.IGNORECASE
)
MAX_SENTENCES = 400


def split_sentences(text: str) -> list[str]:
    """Split on ., !, ? and the Bangla danda, but not after common abbreviations."""
    sentences, start = [], 0
    for match in re.finditer(r"[.!?\u0964]+[\"'\u201d\u2019)]*(?:\s+|$)|\n{2,}", text):
        candidate = text[start : match.end()].strip()
        following = text[match.end() : match.end() + 1]
        if match.group().startswith(".") and (_ABBREVIATIONS.search(candidate) or following.islower()):
            continue
        if candidate:
            sentences.append(" ".join(candidate.split()))
        start = match.end()
    if tail := " ".join(text[start:].split()):
        sentences.append(tail)
    return sentences


def _content(text: str) -> list[str]:
    return [w for w in tokenise(text) if w not in STOPWORDS and len(w) > 1]


def _rank(similarity: np.ndarray, damping: float = 0.85) -> np.ndarray:
    """PageRank by power iteration."""
    n = len(similarity)
    totals = similarity.sum(axis=1, keepdims=True)
    transition = np.divide(similarity, totals, out=np.full_like(similarity, 1 / n), where=totals > 0)
    rank = np.full(n, 1 / n)
    for _ in range(100):
        updated = (1 - damping) / n + damping * rank @ transition
        if np.abs(updated - rank).sum() < 1e-8:
            break
        rank = updated
    return rank


def summarise(text: str, sentences: int = 3) -> list[tuple[int, str]]:
    """Return the most central sentences as ``(position, sentence)``, in reading order."""
    pieces = split_sentences(text)
    if len(pieces) < 3:
        raise InputError("Write at least three sentences to summarise.")
    if len(pieces) > MAX_SENTENCES:
        raise InputError(f"The text is too long. Use at most {MAX_SENTENCES} sentences.")
    words = [Counter(_content(piece)) for piece in pieces]
    documents = Counter(w for bag in words for w in bag)
    index = {w: i for i, w in enumerate(documents)}
    matrix = np.zeros((len(pieces), max(1, len(index))))
    for row, bag in enumerate(words):
        for word, count in bag.items():
            matrix[row, index[word]] = count * np.log(1 + len(pieces) / documents[word])
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    matrix = np.divide(matrix, norms, out=np.zeros_like(matrix), where=norms > 0)
    similarity = matrix @ matrix.T
    np.fill_diagonal(similarity, 0)
    ranks = _rank(similarity)
    chosen: list[int] = []
    for i in np.argsort(-ranks):
        # Skip sentences that mostly repeat one already chosen.
        if all(similarity[i, j] < 0.6 for j in chosen):
            chosen.append(int(i))
        if len(chosen) == sentences:
            break
    return [(i, pieces[i]) for i in sorted(chosen)]


def keywords(text: str, count: int = 8) -> list[tuple[str, float]]:
    """Rank words by how central they are in the network of nearby words."""
    words = _content(text)
    vocabulary = list(dict.fromkeys(words))[:2000]
    if not vocabulary:
        return []
    index = {w: i for i, w in enumerate(vocabulary)}
    graph = np.zeros((len(vocabulary), len(vocabulary)))
    for i, word in enumerate(words):
        for other in words[i + 1 : i + 4]:
            if word != other and word in index and other in index:
                graph[index[word], index[other]] += 1
                graph[index[other], index[word]] += 1
    ranks = _rank(graph)
    return [(vocabulary[i], float(ranks[i])) for i in np.argsort(-ranks)[:count]]
