"""Command line: ``python -m digits photo.png``."""

from __future__ import annotations

import argparse
from pathlib import Path

from shared import InputError, read_image

from . import predict


def main() -> None:
    parser = argparse.ArgumentParser(prog="digits", description="Recognise a handwritten digit.")
    parser.add_argument("image", type=Path)
    args = parser.parse_args()
    try:
        result = predict(read_image(args.image.read_bytes(), mode="L"))
    except (InputError, OSError) as error:
        parser.exit(2, f"error: {error}\n")
    print(f"digit: {result.digit}")
    for digit, probability in enumerate(result.probabilities):
        print(f"  {digit}  {probability:6.1%}  {'#' * round(probability * 40)}")


if __name__ == "__main__":
    main()
