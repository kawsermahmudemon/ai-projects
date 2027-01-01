"""The web application: seven project APIs, one interface and the protections around them."""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections import OrderedDict
from pathlib import Path

import automl.api
import chatbot.api
import digits.api
import genai.api
import textlab.api
import tinygpt.api
import vision.api
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from shared import InputError

logger = logging.getLogger("studio")
STATIC = Path(__file__).parent / "static"
ROUTERS = [
    chatbot.api.router,
    vision.api.router,
    digits.api.router,
    genai.api.router,
    tinygpt.api.router,
    automl.api.router,
    textlab.api.router,
]
CONTENT_POLICY = (
    "default-src 'none'; script-src 'self'; style-src 'self'; font-src 'self'; img-src 'self' data: blob:; "
    "media-src 'self' blob:; connect-src 'self'; form-action 'none'; base-uri 'none'; frame-ancestors {frames}"
)
# The interactive API reference is loaded from a CDN by FastAPI, so only /docs gets a wider policy.
DOCS_POLICY = (
    "default-src 'none'; script-src 'unsafe-inline' https://cdn.jsdelivr.net; style-src 'unsafe-inline' "
    "https://cdn.jsdelivr.net; img-src data: https://fastapi.tiangolo.com; connect-src 'self'; frame-ancestors 'none'"
)


class RateLimiter:
    """A token bucket per visitor: short bursts are fine, constant hammering is not."""

    def __init__(self, per_minute: int) -> None:
        self.capacity = per_minute
        self._buckets: OrderedDict[str, tuple[float, float]] = OrderedDict()
        self._lock = threading.Lock()

    def allow(self, visitor: str) -> bool:
        now = time.monotonic()
        with self._lock:
            tokens, last = self._buckets.pop(visitor, (float(self.capacity), now))
            tokens = min(self.capacity, tokens + (now - last) * self.capacity / 60)
            allowed = tokens >= 1
            self._buckets[visitor] = (tokens - allowed, now)
            while len(self._buckets) > 10_000:
                self._buckets.popitem(last=False)
            return allowed


class Guard:
    """Reject oversized or too frequent API calls and add security headers to every response."""

    def __init__(self, app: ASGIApp, per_minute: int, frames: str) -> None:
        self.app = app
        self.max_megabytes = int(os.getenv("MAX_UPLOAD_MB", "10"))
        self.ip_header = os.getenv("CLIENT_IP_HEADER", "").lower().encode()
        self.limiter = RateLimiter(per_minute) if per_minute else None
        self.policy = CONTENT_POLICY.format(frames=frames)
        self.framing = frames == "'none'"

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        path = scope["path"]
        docs = path.startswith("/docs")

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                extra = {
                    "content-security-policy": DOCS_POLICY if docs else self.policy,
                    "x-content-type-options": "nosniff",
                    "referrer-policy": "no-referrer",
                    "permissions-policy": "camera=(self), microphone=(), geolocation=()",
                }
                if self.framing:
                    extra["x-frame-options"] = "DENY"
                if path.startswith("/api/"):
                    extra["cache-control"] = "no-store"
                elif not path.startswith("/fonts/"):
                    extra["cache-control"] = "no-cache"
                message["headers"] = [*message["headers"], *((k.encode(), v.encode()) for k, v in extra.items())]
            await send(message)

        async def refuse(status: int, detail: str) -> None:
            await JSONResponse({"detail": detail}, status)(scope, receive, send_with_headers)

        if path.startswith("/api/") and scope["method"] != "GET":
            visitor = scope["client"][0] if scope.get("client") else "unknown"
            if self.ip_header:
                visitor = dict(scope["headers"]).get(self.ip_header, visitor.encode()).decode("latin-1")
            if self.limiter and not self.limiter.allow(visitor):
                await refuse(429, "Too many requests. Wait a few seconds and try again.")
                return
            # The body is read here, so a missing or false Content-Length cannot get past the limit.
            chunks, size, more = [], 0, True
            while more:
                message = await receive()
                if message["type"] == "http.disconnect":
                    return
                chunk = message.get("body", b"")
                size += len(chunk)
                if size > self.max_megabytes * 1024 * 1024:
                    await refuse(413, f"The file is too large. The limit is {self.max_megabytes} MB.")
                    return
                chunks.append(chunk)
                more = message.get("more_body", False)
            body, delivered = b"".join(chunks), False

            async def replay() -> Message:
                nonlocal delivered
                if delivered:
                    return await receive()
                delivered = True
                return {"type": "http.request", "body": body, "more_body": False}

            await self.app(scope, replay, send_with_headers)
            return
        await self.app(scope, receive, send_with_headers)


def _overview() -> dict:
    """Headline results for the front page, read from the files that training wrote."""

    def metrics(module) -> dict:
        return json.loads((module.ARTIFACTS / "metrics.json").read_text())

    digit, text, language, images = (metrics(m) for m in (digits, textlab, tinygpt, genai))
    return {
        "digits_accuracy": digit["test_accuracy"],
        "digits_parameters": digit["parameters"],
        "sentiment_accuracy": text["sentiment"]["test_accuracy"],
        "topics_accuracy": text["topics"]["test_accuracy"],
        "writer_parameters": language["parameters"],
        "writer_perplexity": language["test_perplexity"],
        "images_parameters": images["parameters"],
    }


def create_app(per_minute: int | None = None) -> FastAPI:
    """Build the application. ``RATE_LIMIT`` sets allowed API writes per minute and visitor; 0 disables it."""
    if per_minute is None:
        per_minute = int(os.getenv("RATE_LIMIT", "240"))
    app = FastAPI(title="AI Projects", version="3.0.0", redoc_url=None)
    # FRAME_ANCESTORS lets hosts that show the app inside their own page, such as Hugging Face Spaces, do so.
    app.add_middleware(Guard, per_minute=per_minute, frames=os.getenv("FRAME_ANCESTORS", "'none'"))
    for router in ROUTERS:
        app.include_router(router)
    overview = _overview()

    @app.get("/healthz", include_in_schema=False)
    def health() -> dict:
        return {"status": "ok"}

    @app.get("/api/overview", tags=["studio"])
    def results() -> dict:
        """Headline test results of the models trained in this repository."""
        return overview

    @app.exception_handler(InputError)
    def bad_input(_: Request, error: InputError) -> JSONResponse:
        return JSONResponse({"detail": str(error)}, 422)

    @app.exception_handler(RequestValidationError)
    def invalid(_: Request, error: RequestValidationError) -> JSONResponse:
        problems = [f"{e['loc'][-1]}: {e['msg'].removeprefix('Value error, ')}" for e in error.errors()]
        return JSONResponse({"detail": "; ".join(problems)}, 422)

    @app.exception_handler(Exception)
    def crashed(request: Request, error: Exception) -> JSONResponse:
        logger.error("unhandled error on %s", request.url.path, exc_info=error)
        return JSONResponse({"detail": "Something went wrong on the server. Try again."}, 500)

    app.mount("/", StaticFiles(directory=STATIC, html=True), name="static")
    return app
