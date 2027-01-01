"""Download MNIST and Fashion-MNIST and merge them into one 20-class image set."""

from __future__ import annotations

import gzip
import hashlib
import urllib.request
from pathlib import Path

import numpy as np

SOURCES = {
    "mnist": "https://raw.githubusercontent.com/fgnt/mnist/master/",
    "fashion": "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/",
}
SHA256 = {
    "mnist-train-images-idx3-ubyte.gz": "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",
    "mnist-train-labels-idx1-ubyte.gz": "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c",
    "fashion-train-images-idx3-ubyte.gz": "3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84",
    "fashion-train-labels-idx1-ubyte.gz": "a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845",
}


def _fetch(cache: Path, name: str) -> bytes:
    path = cache / name
    if not path.exists():
        source, _, remote = name.partition("-")
        cache.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(SOURCES[source] + remote, timeout=120) as response:
            path.write_bytes(response.read())
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != SHA256[name]:
        path.unlink()
        raise ValueError(f"Checksum mismatch for {name}; the file was removed, try again.")
    return gzip.decompress(payload)


def load(cache: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return uint8 images ``(120000, 28, 28)`` and labels 0-9 (digits) and 10-19 (clothing)."""
    images, labels = [], []
    for offset, source in enumerate(("mnist", "fashion")):
        raw = _fetch(cache, f"{source}-train-images-idx3-ubyte.gz")
        images.append(np.frombuffer(raw, np.uint8, offset=16).reshape(-1, 28, 28))
        raw = _fetch(cache, f"{source}-train-labels-idx1-ubyte.gz")
        labels.append(np.frombuffer(raw, np.uint8, offset=8).astype(np.int64) + 10 * offset)
    return np.concatenate(images), np.concatenate(labels)
