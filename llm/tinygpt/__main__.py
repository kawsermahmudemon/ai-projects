"""Command line: ``python -m tinygpt "ROMEO:"``."""

from __future__ import annotations

import argparse

from shared import InputError

from . import generate


def main() -> None:
    parser = argparse.ArgumentParser(prog="tinygpt", description="Write in the style of Shakespeare.")
    parser.add_argument("prompt", nargs="?", default="ROMEO:")
    parser.add_argument("--tokens", type=int, default=150)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    print(args.prompt, end="", flush=True)
    try:
        for token in generate(args.prompt, args.tokens, args.temperature, args.top_k, args.top_p, args.seed):
            print(token.text, end="", flush=True)
    except InputError as error:
        parser.exit(2, f"\nerror: {error}\n")
    print()


if __name__ == "__main__":
    main()
