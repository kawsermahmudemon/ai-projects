"""HTTP routes for the chatbot. Every visitor has a private conversation that expires."""

from __future__ import annotations

import secrets
import threading
import time
from collections import OrderedDict

from fastapi import APIRouter, File, Header, HTTPException, Response, UploadFile
from pydantic import BaseModel, Field

from . import ChatBot
from .documents import extract_text

router = APIRouter(prefix="/api/chat", tags=["chatbot"])
IDLE_SECONDS, MAX_SESSIONS = 3600, 500


class Sessions:
    """Conversations kept in memory: the oldest go first when space or time runs out."""

    def __init__(self) -> None:
        self._items: OrderedDict[str, tuple[float, ChatBot, threading.Lock]] = OrderedDict()
        self._lock = threading.Lock()

    def create(self) -> str:
        key = secrets.token_urlsafe(24)
        with self._lock:
            self._expire()
            self._items[key] = (time.monotonic(), ChatBot(), threading.Lock())
            while len(self._items) > MAX_SESSIONS:
                self._items.popitem(last=False)
        return key

    def get(self, key: str) -> tuple[ChatBot, threading.Lock]:
        with self._lock:
            self._expire()
            if key not in self._items:
                raise HTTPException(404, "This conversation has expired. Start a new one.")
            _, bot, lock = self._items.pop(key)
            self._items[key] = (time.monotonic(), bot, lock)
            return bot, lock

    def delete(self, key: str) -> None:
        with self._lock:
            self._items.pop(key, None)

    def _expire(self) -> None:
        limit = time.monotonic() - IDLE_SECONDS
        while self._items and next(iter(self._items.values()))[0] < limit:
            self._items.popitem(last=False)


sessions = Sessions()


class Message(BaseModel):
    message: str = Field(min_length=1, max_length=2000)


@router.post("/sessions", status_code=201)
def start() -> dict:
    """Start a conversation. Send the returned id as the ``X-Session`` header."""
    return {"session": sessions.create()}


@router.delete("/sessions", status_code=204)
def end(x_session: str = Header()) -> Response:
    """Delete a conversation together with its documents."""
    sessions.delete(x_session)
    return Response(status_code=204)


@router.post("/messages")
def send(body: Message, x_session: str = Header()) -> dict:
    bot, lock = sessions.get(x_session)
    with lock:
        reply = bot.reply(body.message)
    return {"text": reply.text, "kind": reply.kind, "sources": reply.sources, "generated": reply.generated}


@router.post("/documents", status_code=201)
def add(file: UploadFile = File(...), x_session: str = Header()) -> dict:
    """Add a PDF, text or Markdown file to this conversation only."""
    bot, lock = sessions.get(x_session)
    name = (file.filename or "document").replace("\\", "/").rsplit("/", 1)[-1][:120]
    text = extract_text(name, file.file.read())
    with lock:
        passages = bot.add_document(name, text)
        return {"name": name, "passages": passages, "documents": list(bot.documents)}


@router.delete("/documents/{name}")
def remove(name: str, x_session: str = Header()) -> dict:
    bot, lock = sessions.get(x_session)
    with lock:
        bot.remove_document(name)
        return {"documents": list(bot.documents)}
