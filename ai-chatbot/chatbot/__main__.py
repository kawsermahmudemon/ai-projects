"""Command line: ``python -m chatbot`` or ``python -m chatbot --document report.pdf``."""

from __future__ import annotations

import argparse
from pathlib import Path

from shared import InputError

from . import ChatBot
from .documents import extract_text


def main() -> None:
    parser = argparse.ArgumentParser(prog="chatbot", description="Ask questions in the terminal.")
    parser.add_argument("--document", type=Path, action="append", default=[], help="PDF, .txt or .md file")
    args = parser.parse_args()
    bot = ChatBot()
    try:
        for path in args.document:
            print(
                f"added {path.name}: {bot.add_document(path.name, extract_text(path.name, path.read_bytes()))} passages"
            )
    except (InputError, OSError) as error:
        parser.exit(2, f"error: {error}\n")
    print("Ask a question. Press Ctrl+C or type 'exit' to leave.")
    while True:
        try:
            message = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if message.lower() in ("exit", "quit"):
            break
        if message:
            reply = bot.reply(message)
            print(f"bot> {reply.text}")
            if reply.sources:
                best = reply.sources[0]
                print(f"     source: {best['source']}, {best['heading'] or 'start'} ({best['score']:.0%} match)")


if __name__ == "__main__":
    main()
