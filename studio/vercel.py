"""Entry point for Vercel, which runs the app as functions instead of one long-lived server."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
# The projects live in folders of their own, so make them importable without installing the package.
for folder in (
    "",
    "ai-chatbot",
    "computer-vision",
    "deep-learning",
    "generative-ai",
    "llm",
    "machine-learning",
    "natural-language-processing",
):
    path = str(ROOT / folder)
    if path not in sys.path:
        sys.path.append(path)

os.environ.setdefault("AI_PROJECTS_CACHE", "/tmp/ai-projects")  # noqa: S108 - the only writable folder there
os.environ.setdefault("MAX_UPLOAD_MB", "4")
os.environ.setdefault("CLIENT_IP_HEADER", "x-real-ip")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

from studio.app import create_app  # noqa: E402

app = create_app()
