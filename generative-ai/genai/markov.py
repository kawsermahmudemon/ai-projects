"""Word-level Markov chain text generator with back-off to shorter contexts."""

from __future__ import annotations

import random
from collections import defaultdict
from pathlib import Path

from shared import InputError

CORPUS = Path(__file__).parent / "data" / "shakespeare_passages.txt"


class MarkovChain:
    """Learns which words follow each context of up to ``order`` words."""

    def __init__(self, text: str, order: int = 2) -> None:
        if order < 1:
            raise InputError("order must be at least 1")
        words = text.split()
        if len(words) <= order:
            raise InputError("The text is too short for this order.")
        self.order = order
        self.words = words
        self.next: dict[tuple[str, ...], list[str]] = defaultdict(list)
        self.starts: list[tuple[str, ...]] = []
        for i in range(len(words) - 1):
            for n in range(1, order + 1):
                if i - n + 1 >= 0:
                    self.next[tuple(words[i - n + 1 : i + 1])].append(words[i + 1])
            if (i == 0 or words[i - 1][-1] in ".!?") and i + order <= len(words):
                self.starts.append(tuple(words[i : i + order]))

    def generate(self, length: int = 50, prompt: str = "", seed: int | None = None) -> str:
        """Return ``length`` words, continuing ``prompt`` when it is given."""
        rng = random.Random(seed)
        output = prompt.split() or list(rng.choice(self.starts))
        while len(output) < length:
            for n in range(min(self.order, len(output)), 0, -1):
                options = self.next.get(tuple(output[-n:]))
                if options:
                    output.append(rng.choice(options))
                    break
            else:
                output.append(rng.choice(self.words))
        return " ".join(output)
