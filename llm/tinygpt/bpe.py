"""Byte-level byte-pair encoding, written from scratch.

Works on any Unicode text: characters never seen in training simply fall back to
their UTF-8 bytes, so ``decode(encode(text)) == text`` always holds.
"""

from __future__ import annotations

import itertools
import json
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

# Words keep their leading space, as in GPT-2, so spacing survives a round trip.
SPLIT = re.compile(r" ?[^\W\d_]+| ?\d+| ?(?:[^\w\s]|_)+|\s+(?!\S)|\s+")
Pair = tuple[int, int]


def _merge(ids: tuple[int, ...], pair: Pair, new_id: int) -> tuple[int, ...]:
    merged, i = [], 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            merged.append(new_id)
            i += 2
        else:
            merged.append(ids[i])
            i += 1
    return tuple(merged)


class Tokenizer:
    """Encode text to token ids and back."""

    def __init__(self, merges: list[Pair]) -> None:
        self.merges = merges
        self.ranks = {pair: 256 + i for i, pair in enumerate(merges)}
        self.vocab = [bytes([i]) for i in range(256)]
        for left, right in merges:
            self.vocab.append(self.vocab[left] + self.vocab[right])
        self._encode_chunk = lru_cache(maxsize=20_000)(self._encode_chunk_uncached)

    def __len__(self) -> int:
        return len(self.vocab)

    @classmethod
    def train(cls, text: str, vocab_size: int) -> Tokenizer:
        """Learn merges by repeatedly joining the most frequent adjacent pair."""
        if vocab_size < 256:
            raise ValueError("vocab_size must be at least 256 (one token per byte)")
        words = Counter(tuple(chunk.encode()) for chunk in SPLIT.findall(text))
        merges: list[Pair] = []
        while len(merges) < vocab_size - 256:
            pairs: Counter[Pair] = Counter()
            for word, count in words.items():
                for pair in itertools.pairwise(word):
                    pairs[pair] += count
            if not pairs:
                break
            best = max(pairs, key=lambda pair: (pairs[pair], pair))
            new_id = 256 + len(merges)
            merges.append(best)
            updated: Counter[tuple[int, ...]] = Counter()
            for word, count in words.items():
                updated[_merge(word, best, new_id)] += count
            words = updated
        return cls(merges)

    def _encode_chunk_uncached(self, chunk: str) -> tuple[int, ...]:
        ids = tuple(chunk.encode())
        while len(ids) > 1:
            candidates = [p for p in itertools.pairwise(ids) if p in self.ranks]
            if not candidates:
                break
            pair = min(candidates, key=self.ranks.__getitem__)
            ids = _merge(ids, pair, self.ranks[pair])
        return ids

    def encode(self, text: str) -> list[int]:
        return [token for chunk in SPLIT.findall(text) for token in self._encode_chunk(chunk)]

    def decode(self, ids: list[int]) -> str:
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")

    def token_text(self, token: int) -> str:
        return self.vocab[token].decode("utf-8", errors="replace")

    def save(self, path: Path) -> None:
        path.write_text(json.dumps({"type": "byte-bpe", "merges": self.merges}))

    @classmethod
    def load(cls, path: Path) -> Tokenizer:
        return cls([(a, b) for a, b in json.loads(path.read_text())["merges"]])
