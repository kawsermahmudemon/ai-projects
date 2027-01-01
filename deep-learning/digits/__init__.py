"""Handwritten digit recognition that shows which strokes drove each answer."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from shared import InputError, onnx_session, softmax

ARTIFACTS = Path(__file__).parent / "artifacts"


@dataclass(frozen=True)
class Prediction:
    digit: int
    probabilities: np.ndarray  # (10,)
    evidence: np.ndarray  # (14, 14), signed contribution to the winning logit
    network_input: np.ndarray  # (28, 28) uint8, what the model actually saw


def normalise(image: Image.Image) -> np.ndarray:
    """Turn any drawing or photo of a digit into the format MNIST uses.

    MNIST digits are white on black, scaled to fit 20x20 and centred by mass in 28x28.
    Skipping this step is the usual reason a 99% model fails on real drawings.
    """
    pixels = np.asarray(image.convert("L"), dtype=np.float32)
    border = np.concatenate([pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]])
    if np.median(border) > 127:
        pixels = 255 - pixels
    pixels = pixels - np.percentile(pixels, 5)
    if pixels.max() < 40:
        raise InputError("The image looks empty. Draw a digit first.")
    pixels = np.clip(pixels / pixels.max(), 0, 1)
    pixels[pixels < 0.25] = 0

    rows, cols = np.nonzero(pixels.max(axis=1))[0], np.nonzero(pixels.max(axis=0))[0]
    crop = pixels[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]
    scale = 20 / max(crop.shape)
    size = (max(1, round(crop.shape[1] * scale)), max(1, round(crop.shape[0] * scale)))
    small = np.asarray(
        Image.fromarray((crop * 255).astype(np.uint8)).resize(size, Image.Resampling.LANCZOS), dtype=np.float32
    )
    total = small.sum()
    if total == 0:
        raise InputError("The image looks empty. Draw a digit first.")
    centre_y = (small.sum(axis=1) @ np.arange(small.shape[0])) / total
    centre_x = (small.sum(axis=0) @ np.arange(small.shape[1])) / total
    top = int(np.clip(round(13.5 - centre_y), 0, 28 - small.shape[0]))
    left = int(np.clip(round(13.5 - centre_x), 0, 28 - small.shape[1]))
    canvas = np.zeros((28, 28), dtype=np.uint8)
    canvas[top : top + small.shape[0], left : left + small.shape[1]] = small.astype(np.uint8)
    return canvas


def predict(image: Image.Image) -> Prediction:
    """Classify one digit and explain the decision with its exact class activation map."""
    canvas = normalise(image)
    session = onnx_session(ARTIFACTS / "digitnet.onnx")
    logits, cams = session.run(None, {"image": canvas[None, None].astype(np.float32) / 255})
    digit = int(logits[0].argmax())
    return Prediction(digit, softmax(logits[0]), cams[0, digit], canvas)
