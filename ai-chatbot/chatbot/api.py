"""HTTP routes for the chatbot.

The server remembers nothing. The browser keeps the documents and the conversation and
sends what is needed with every question, so visitors can never see each other's files
and any server can answer any request.
"""

from __future__ import annotations

from fastapi import APIRouter, File, UploadFile
from pydantic import BaseModel, Field

from . import MAX_DOCUMENTS, ChatBot
from .documents import MAX_CHARACTERS, extract_text
from .search import split_document

router = APIRouter(prefix="/api/chat", tags=["chatbot"])


class Document(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    text: str = Field(min_length=1, max_length=MAX_CHARACTERS)


class Exchange(BaseModel):
    question: str = Field(max_length=2000)
    answer: str = Field(max_length=5000)


class Question(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    topic: str = Field("", max_length=2000, description="The `topic` of the previous reply, for follow-up questions")
    documents: list[Document] = Field([], max_length=MAX_DOCUMENTS)
    history: list[Exchange] = Field([], max_length=3, description="The latest exchanges, oldest first")


@router.post("/messages")
def send(body: Question) -> dict:
    bot = ChatBot()
    for document in body.documents:
        bot.add_document(document.name, document.text)
    bot.topic = body.topic
    bot.history = [(e.question, e.answer) for e in body.history]
    reply = bot.reply(body.message)
    return {
        "text": reply.text,
        "kind": reply.kind,
        "sources": reply.sources,
        "generated": reply.generated,
        "topic": bot.topic,
    }


@router.post("/documents")
def read(file: UploadFile = File(...)) -> dict:
    """Extract the text of a PDF, text or Markdown file and hand it back. Nothing is kept."""
    name = (file.filename or "document").replace("\\", "/").rsplit("/", 1)[-1][-120:]
    text = extract_text(name, file.file.read())
    return {
        "name": name,
        "text": text,
        "passages": len(split_document(name, text)),
        "shortened": len(text) >= MAX_CHARACTERS,
    }
