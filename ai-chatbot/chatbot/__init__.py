"""A question-answering chatbot that shows where every answer comes from."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from shared import InputError

from .llm import LanguageModel
from .search import Hit, Index, Passage, split_document, words

KNOWLEDGE = Path(__file__).parent / "knowledge"
MAX_DOCUMENTS, MAX_HISTORY = 5, 50
_POINTS_BACK = re.compile(r"\b(?:it|its|that|this|they|them|these|those)\b|এটা|এটি|সেটা|ওটা|এগুলো|এর ")


@dataclass(frozen=True)
class Reply:
    text: str
    kind: str  # "small_talk", "answer" or "unknown"
    sources: list[dict] = field(default_factory=list)
    generated: bool = False


def _tidy(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s\u0980-\u09FF]", " ", text.lower()).split())


@lru_cache(maxsize=1)
def _small_talk() -> dict[str, dict]:
    """Map each known phrase to its replies."""
    intents = json.loads((KNOWLEDGE / "small_talk.json").read_text(encoding="utf-8"))
    return {_tidy(phrase): intent for intent in intents for phrase in intent["phrases"]}


@lru_cache(maxsize=1)
def _library() -> tuple[Passage, ...]:
    return tuple(
        passage
        for path in sorted(KNOWLEDGE.glob("*.md"))
        for passage in split_document(
            path.stem.replace("_", " ").capitalize().replace("Ai ", "AI "), path.read_text(encoding="utf-8")
        )
    )


@lru_cache(maxsize=1)
def _library_index() -> Index:
    return Index(list(_library()))


def _is_follow_up(question: str) -> bool:
    """True for "tell me more" or "why does it matter?", which lean on the previous question."""
    content = len(words(question))
    return content == 0 or (content <= 2 and bool(_POINTS_BACK.search(question.lower())))


def _best_sentences(question: str, text: str, limit: int = 3) -> str:
    """Pick the consecutive sentences that share most words with the question."""
    sentences = [s for s in re.split(r"(?<=[.!?\u0964])\s+|\n", text) if s.strip()]
    if len(sentences) <= limit:
        return " ".join(sentences)
    asked = set(words(question))
    overlap = [len(asked & set(words(s))) for s in sentences]
    start = max(range(len(sentences) - limit + 1), key=lambda i: (sum(overlap[i : i + limit]), overlap[i], -i))
    return " ".join(sentences[start : start + limit])


class ChatBot:
    """One conversation: its history and the documents that were added to it."""

    def __init__(self, language_model: Callable[[], LanguageModel | None] = LanguageModel.from_environment) -> None:
        self.history: list[tuple[str, str]] = []
        self.documents: dict[str, list[Passage]] = {}
        self._index: Index | None = None
        self._topic = ""
        self._language_model = language_model

    def add_document(self, name: str, text: str) -> int:
        """Add a document. From then on, questions are answered from the added documents only."""
        if name not in self.documents and len(self.documents) >= MAX_DOCUMENTS:
            raise InputError(f"A conversation can hold {MAX_DOCUMENTS} documents. Remove one first.")
        passages = split_document(name, text)
        if not passages:
            raise InputError("The document is empty.")
        self.documents[name] = passages
        self._rebuild()
        return len(passages)

    def remove_document(self, name: str) -> None:
        self.documents.pop(name, None)
        self._rebuild()

    def _rebuild(self) -> None:
        passages = [p for group in self.documents.values() for p in group]
        self._index = Index(passages) if passages else None
        self._topic = ""

    def _search(self, question: str) -> list[Hit]:
        # Added documents are what the question is about, so a weaker match is still worth showing.
        index, minimum = (self._index, 0.3) if self._index else (_library_index(), 0.45)
        if self._topic and _is_follow_up(question):
            return index.search(f"{self._topic} {question}", minimum=minimum)
        hits = index.search(question, minimum=minimum)
        if hits:
            self._topic = question
        return hits

    def reply(self, message: str) -> Reply:
        message = message.strip()
        if not message:
            raise InputError("Write a message first.")
        reply = self._reply(message)
        self.history = [*self.history, (message, reply.text)][-MAX_HISTORY:]
        return reply

    def _reply(self, message: str) -> Reply:
        intent = _small_talk().get(_tidy(message))
        if intent:
            # Rotate through the replies instead of picking at random, so tests and users see stable behaviour.
            return Reply(intent["replies"][len(self.history) % len(intent["replies"])], "small_talk")
        hits = self._search(message)
        bangla = bool(re.search(r"[\u0980-\u09FF]", message))
        if not hits:
            where = "the documents you added" if self.documents else "my notes"
            text = f"I could not find that in {where}. Try other words, or add a document that covers it."
            if bangla:
                text = "এর উত্তর আমার কাছে থাকা লেখায় পাইনি। অন্যভাবে জিজ্ঞেস করুন, অথবা এ বিষয়ের একটা ডকুমেন্ট যোগ করুন।"
            return Reply(text, "unknown")
        sources = [
            {"source": h.passage.source, "heading": h.passage.heading, "text": h.passage.text, "score": h.score}
            for h in hits
        ]
        model = self._language_model()
        if model and (text := model.answer(message, [h.passage.text for h in hits], self.history)):
            return Reply(text, "answer", sources, generated=True)
        return Reply(_best_sentences(message, hits[0].passage.text), "answer", sources)
