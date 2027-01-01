"""Image generation with a flow-matching model trained from scratch."""

from __future__ import annotations

import itertools
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from shared import InputError, onnx_session

ARTIFACTS = Path(__file__).parent / "artifacts"
CLASSES = [str(d) for d in range(10)] + [
    "T-shirt", "trousers", "pullover", "dress", "coat", "sandal", "shirt", "sneaker", "bag", "ankle boot",
]  # fmt: skip
NULL_CLASS = len(CLASSES)
MAX_IMAGES, MAX_STEPS = 16, 50


def _velocity(x: np.ndarray, t: float, labels: np.ndarray, guidance: float) -> np.ndarray:
    """Predicted velocity, pushed towards the label by classifier-free guidance."""
    session = onnx_session(ARTIFACTS / "flow_unet.onnx")
    n = len(x)
    if guidance == 1.0:
        return session.run(None, {"x": x, "t": np.full(n, t, np.float32), "label": labels})[0]
    both = {
        "x": np.concatenate([x, x]),
        "t": np.full(2 * n, t, np.float32),
        "label": np.concatenate([labels, np.full(n, NULL_CLASS, np.int64)]),
    }
    conditional, unconditional = np.split(session.run(None, both)[0], 2)
    return unconditional + guidance * (conditional - unconditional)


def _to_pixels(x: np.ndarray) -> np.ndarray:
    return np.clip((x[:, 0] + 1) * 127.5, 0, 255).round().astype(np.uint8)


def sample_steps(
    label: int, count: int = 8, steps: int = 20, guidance: float = 2.0, seed: int = 0
) -> Iterator[np.ndarray]:
    """Yield the batch after every solver step, from pure noise to finished images.

    Uses Heun's second-order method except for the final step, which is plain Euler.
    """
    if not 0 <= label < len(CLASSES):
        raise InputError(f"label must be between 0 and {len(CLASSES) - 1}")
    if not 1 <= count <= MAX_IMAGES or not 2 <= steps <= MAX_STEPS or not 1 <= guidance <= 8:
        raise InputError("count must be 1-16, steps 2-50 and guidance 1-8")
    x = np.random.default_rng(seed).standard_normal((count, 1, 28, 28)).astype(np.float32)
    labels = np.full(count, label, np.int64)
    times = np.linspace(0, 1, steps + 1)
    yield _to_pixels(x)
    for now, after in itertools.pairwise(times):
        width = np.float32(after - now)
        slope = _velocity(x, now, labels, guidance)
        if after < 1:
            slope = (slope + _velocity(x + width * slope, after, labels, guidance)) / 2
        x = x + width * slope
        yield _to_pixels(x)


def sample(label: int, **options) -> np.ndarray:
    """Return finished images as uint8 ``(count, 28, 28)``."""
    *_, images = sample_steps(label, **options)
    return images


def grid(images: np.ndarray, columns: int = 4, scale: int = 4) -> np.ndarray:
    """Tile images into one picture."""
    rows = -(-len(images) // columns)
    sheet = np.zeros((rows * 28, columns * 28), np.uint8)
    for i, image in enumerate(images):
        r, c = divmod(i, columns)
        sheet[r * 28 : (r + 1) * 28, c * 28 : (c + 1) * 28] = image
    return sheet.repeat(scale, 0).repeat(scale, 1)
