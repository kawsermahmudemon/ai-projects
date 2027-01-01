"""Passage search that needs no pretrained model and works for English and Bangla.

Ranking is BM25 with two additions: words the index does not know are matched to their
closest known spelling, and scores are scaled to the share of the question that a
passage covers, so one threshold can tell a real answer from a coincidence.
"""

from __future__ import annotations

import difflib
import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache

# Combining marks must count as letters, or Bangla words fall apart at every vowel sign.
_WORD = re.compile(r"[\w\u0980-\u09FF]+")
STOPWORDS = frozenset(
    unicodedata.normalize(
        "NFC",
        "a an and are as at be been but by can could define describe did difference do does doing done explain for from "
        "had has have how i if in into is it its like long many me mean means more much my of often on or our please s say says should show so some "
        "t tell than that the their them then there these they this those to us use used was we were what whats when "
        "where which who whom whose why will with work works would you your about between "
        "আমি আমার আমাকে আপনি আপনার তুমি তোমার কি কী কে কেন কোন কোথায় কখন কিভাবে কীভাবে কেমন কত কাকে বলে বলতে বোঝায় মানে "
        "এই সেই ও এবং বা না হয় হলো হল আছে একটা একটি এর এ তা যে জন্য থেকে করে বলো বলুন আরও আরো",
    ).split()
)


def words(text: str) -> list[str]:
    text = unicodedata.normalize("NFC", text).lower().replace("\u2019", "'")
    return [w for w in _WORD.findall(text) if w not in STOPWORDS]


@dataclass(frozen=True)
class Passage:
    source: str
    heading: str
    text: str


@dataclass(frozen=True)
class Hit:
    passage: Passage
    score: float  # 0-1: how much of the question the passage covers


def split_document(source: str, text: str, limit: int = 700) -> list[Passage]:
    """Cut a document at headings and paragraphs into passages of about ``limit`` characters."""
    passages, heading, buffer = [], "", ""

    def flush() -> None:
        nonlocal buffer
        if buffer.strip():
            passages.append(Passage(source, heading, buffer.strip()))
        buffer = ""

    for block in re.split(r"\n\s*\n", text.replace("\r\n", "\n")):
        block = block.strip()
        while match := re.match(r"#{1,6}\s+(.+?)\s*(?:\n|$)", block):
            flush()
            heading, block = match.group(1), block[match.end() :].strip()
        if not block:
            continue
        for piece in _pieces(" ".join(block.split()), limit):
            if buffer and len(buffer) + len(piece) > limit:
                flush()
            buffer += ("\n" if buffer else "") + piece
    flush()
    return passages


def _pieces(block: str, limit: int) -> list[str]:
    if len(block) <= limit:
        return [block]
    pieces, current = [], ""
    for sentence in re.split(r"(?<=[.!?\u0964])\s+", block):
        for start in range(0, max(len(sentence), 1), limit):
            part = sentence[start : start + limit]
            if current and len(current) + len(part) >= limit:
                pieces.append(current)
                current = ""
            current += (" " if current else "") + part
    return [*pieces, current] if current else pieces


class Index:
    """An in-memory index over a fixed list of passages."""

    def __init__(self, passages: list[Passage]) -> None:
        self.passages = passages
        # A heading states what its passage is about, so its words count twice.
        self._words = [Counter(words(f"{p.heading} {p.heading} {p.text}")) for p in passages]
        self._lengths = [sum(w.values()) for w in self._words]
        self._average = sum(self._lengths) / max(1, len(passages)) or 1.0
        frequency = Counter(term for bag in self._words for term in bag)
        self._idf = {t: self._rarity(n) for t, n in frequency.items()}
        self._closest = lru_cache(maxsize=2000)(self._closest_uncached)

    def _rarity(self, frequency: int) -> float:
        return math.log(1 + (len(self.passages) - frequency + 0.5) / (frequency + 0.5))

    def _closest_uncached(self, term: str) -> tuple[str, float]:
        """The known word nearest to ``term`` and how much a match with it should count."""
        if term in self._idf:
            return term, 1.0
        if len(term) >= 4:
            near = [w for w in self._idf if abs(len(w) - len(term)) <= 2 and w[0] == term[0]]
            if match := difflib.get_close_matches(term, near, n=1, cutoff=0.8):
                return match[0], 0.85
        return term, 0.0

    def search(self, query: str, limit: int = 3, minimum: float = 0.45) -> list[Hit]:
        """Best passages first; nothing at all when the question is about something else."""
        terms = dict.fromkeys(words(query))
        if not terms or not self.passages:
            return []
        matched, ceiling = [], 0.0
        for term in terms:
            known, weight = self._closest(term)
            # Unknown words still count towards the ceiling, so off-topic questions score low.
            ceiling += self._idf.get(known, self._rarity(1))
            if weight:
                matched.append((known, weight))
        hits = []
        for bag, length, passage in zip(self._words, self._lengths, self.passages, strict=True):
            total = 0.0
            for term, weight in matched:
                if count := bag[term]:
                    saturation = count * 2.2 / (count + 1.2 * (0.25 + 0.75 * length / self._average))
                    total += self._idf[term] * weight * min(1.3, saturation)
            hits.append(Hit(passage, total / ceiling))
        hits = sorted((h for h in hits if h.score >= minimum), key=lambda h: -h.score)[:limit]
        return [Hit(h.passage, round(min(h.score, 1.0), 4)) for h in hits]
