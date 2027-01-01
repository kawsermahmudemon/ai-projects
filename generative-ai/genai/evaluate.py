"""Measure how often an independent classifier recognises the generated digits.

    python -m genai.evaluate

The classifier comes from the deep-learning project and was trained on real digits only.
The result is added to ``artifacts/metrics.json``. Clothing is not covered by this test.
"""

from __future__ import annotations

import json

from digits import predict
from PIL import Image

from . import ARTIFACTS, sample


def main(batches: int = 5) -> None:
    right = {}
    for label in range(10):
        images = [image for seed in range(batches) for image in sample(label, count=16, steps=20, seed=1000 + seed)]
        right[label] = sum(predict(Image.fromarray(image)).digit == label for image in images) / len(images)
        print(f"{label}: {right[label]:.1%}", flush=True)
    path = ARTIFACTS / "metrics.json"
    metrics = json.loads(path.read_text())
    metrics["recognised_digits"] = {
        "share": sum(right.values()) / 10,
        "per_digit": right,
        "images": 160 * batches,
        "settings": {"steps": 20, "guidance": 2.0},
    }
    path.write_text(json.dumps(metrics, indent=1) + "\n")
    print(f"all digits: {metrics['recognised_digits']['share']:.1%}")


if __name__ == "__main__":
    main()
