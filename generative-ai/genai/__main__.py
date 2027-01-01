"""Command line.

python -m genai image --label sneaker --out sneakers.png
python -m genai text --prompt "To be"
"""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image

from shared import InputError

from . import CLASSES, grid, sample
from .markov import CORPUS, MarkovChain


def main() -> None:
    parser = argparse.ArgumentParser(prog="genai", description="Generate images or text.")
    commands = parser.add_subparsers(dest="command", required=True)
    image = commands.add_parser("image", help="generate images with the flow-matching model")
    image.add_argument("--label", choices=CLASSES, default="7")
    image.add_argument("--count", type=int, default=16)
    image.add_argument("--steps", type=int, default=20)
    image.add_argument("--guidance", type=float, default=2.0)
    image.add_argument("--seed", type=int, default=0)
    image.add_argument("--out", type=Path, default=Path("generated.png"))
    text = commands.add_parser("text", help="generate text with a Markov chain")
    text.add_argument("--corpus", type=Path, default=CORPUS)
    text.add_argument("--order", type=int, default=2)
    text.add_argument("--length", type=int, default=50)
    text.add_argument("--prompt", default="")
    text.add_argument("--seed", type=int)
    args = parser.parse_args()
    try:
        if args.command == "image":
            images = sample(
                CLASSES.index(args.label),
                count=args.count,
                steps=args.steps,
                guidance=args.guidance,
                seed=args.seed,
            )
            Image.fromarray(grid(images)).save(args.out)
            print(f"saved {args.out}")
        else:
            chain = MarkovChain(args.corpus.read_text(encoding="utf-8"), args.order)
            print(chain.generate(args.length, args.prompt, args.seed))
    except (InputError, OSError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
