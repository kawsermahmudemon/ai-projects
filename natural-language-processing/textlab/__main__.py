"""Command line: ``python -m textlab sentiment "I loved it"`` (or pipe text in)."""

from __future__ import annotations

import argparse
import sys

from shared import InputError

from . import classify, entities, keywords, summarise


def main() -> None:
    parser = argparse.ArgumentParser(prog="textlab", description="Analyse English text.")
    parser.add_argument("task", choices=["sentiment", "topics", "entities", "summary", "keywords"])
    parser.add_argument("text", nargs="?", help="text to analyse; read from standard input when left out")
    args = parser.parse_args()
    text = args.text if args.text is not None else sys.stdin.read()
    if not text.strip():
        parser.exit(2, "error: there is no text to analyse\n")
    try:
        if args.task in ("sentiment", "topics"):
            result = classify(text, args.task)
            print(result.label)
            for name, score in result.scores.items():
                print(f"  {name:<24} {score:.1%}")
            print("  because of: " + ", ".join(f"{word} ({effect:+.2f})" for word, effect in result.reasons[:5]))
        elif args.task == "entities":
            for entity in entities(text):
                print(f"{entity['label']:<12} {entity['text']}")
        elif args.task == "summary":
            print(" ".join(sentence for _, sentence in summarise(text)))
        else:
            for word, score in keywords(text):
                print(f"{score:.3f}  {word}")
    except InputError as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
