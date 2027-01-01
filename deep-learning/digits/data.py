"""MNIST download and loading, with checksums and no framework dependency."""

from __future__ import annotations

import gzip
import hashlib
import urllib.request
from pathlib import Path

import numpy as np

BASE_URL = "https://raw.githubusercontent.com/fgnt/mnist/master/"
FILES = {
    "train-images-idx3-ubyte.gz": "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",
    "train-labels-idx1-ubyte.gz": "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c",
    "t10k-images-idx3-ubyte.gz": "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
    "t10k-labels-idx1-ubyte.gz": "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6",
}


def fetch(name: str, cache: Path) -> Path:
    """Return a verified local copy of one MNIST file, downloading it if needed."""
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / name
    if not path.exists():
        with urllib.request.urlopen(BASE_URL + name, timeout=60) as response:
            payload = response.read()
        path.write_bytes(payload)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != FILES[name]:
        path.unlink()
        raise ValueError(f"Checksum mismatch for {name}; the file was removed, try again.")
    return path


def read_idx(path: Path) -> np.ndarray:
    """Parse the IDX format used by MNIST."""
    with gzip.open(path, "rb") as handle:
        magic = int.from_bytes(handle.read(4), "big")
        shape = [int.from_bytes(handle.read(4), "big") for _ in range(magic & 0xFF)]
        return np.frombuffer(handle.read(), dtype=np.uint8).reshape(shape)


def load_mnist(cache: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``x_train, y_train, x_test, y_test`` as uint8 arrays."""
    arrays = [read_idx(fetch(name, cache)) for name in FILES]
    return arrays[0], arrays[1], arrays[2], arrays[3]
