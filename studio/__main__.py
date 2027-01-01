"""Start the web app: ``python -m studio`` or ``ai-studio``."""

from __future__ import annotations

import argparse
import os

import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(prog="ai-studio", description="Run all seven AI projects in the browser.")
    parser.add_argument("--host", default=os.getenv("HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.getenv("PORT", "8000")))
    args = parser.parse_args()
    uvicorn.run("studio.app:create_app", factory=True, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
