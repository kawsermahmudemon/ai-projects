"""Helpers used by more than one project: ONNX sessions and safe image decoding."""

from __future__ import annotations

import base64
import io
import os
from functools import cache
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps, UnidentifiedImageError

MAX_PIXELS = 40_000_000
Image.MAX_IMAGE_PIXELS = MAX_PIXELS


class InputError(ValueError):
    """The caller sent something unusable. The message is safe to show to users."""


@cache
def onnx_session(path: Path) -> ort.InferenceSession:
    """Load an ONNX model once per process, on the CPU."""
    options = ort.SessionOptions()
    options.intra_op_num_threads = int(os.getenv("ONNX_THREADS", "0"))
    options.log_severity_level = 3
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def read_image(payload: bytes, max_side: int = 1280, mode: str = "RGB") -> Image.Image:
    """Decode an untrusted image, honour its EXIF rotation and shrink it to ``max_side``."""
    try:
        with Image.open(io.BytesIO(payload), formats=("JPEG", "PNG", "WEBP", "BMP")) as image:
            if image.width * image.height > MAX_PIXELS:
                raise InputError("The image is too large. Use one under 40 megapixels.")
            image = ImageOps.exif_transpose(image)
            if image.mode in ("RGBA", "LA", "P", "PA"):
                image = image.convert("RGBA")
                backdrop = Image.new("RGBA", image.size, "white")
                image = Image.alpha_composite(backdrop, image)
            image = image.convert(mode)
            image.thumbnail((max_side, max_side))
            return image
    except InputError:
        raise
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError, Image.DecompressionBombError) as error:
        raise InputError("That file is not a readable JPEG, PNG, WebP or BMP image.") from error


def data_url(image: Image.Image | np.ndarray, kind: str = "PNG", quality: int = 85) -> str:
    """Encode an image for direct use in an ``<img>`` tag."""
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)
    buffer = io.BytesIO()
    image.save(buffer, kind, **({"quality": quality} if kind == "JPEG" else {}))
    return f"data:image/{kind.lower()};base64,{base64.b64encode(buffer.getvalue()).decode()}"


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return shifted / shifted.sum(axis=-1, keepdims=True)
