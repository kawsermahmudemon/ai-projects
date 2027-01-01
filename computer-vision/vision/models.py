"""Pretrained models: where they come from, their licence and a verified local cache.

Everything here is under a permissive licence, so the project can stay MIT.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

ARTIFACTS = Path(__file__).parent / "artifacts"


@dataclass(frozen=True)
class RemoteModel:
    url: str
    sha256: str
    licence: str


REGISTRY = {
    "yolox_s.onnx": RemoteModel(
        "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx",
        "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063",
        "Apache-2.0",
    ),
    "u2netp.onnx": RemoteModel(
        "https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2netp.onnx",
        "309c8469258dda742793dce0ebea8e6dd393174f89934733ecc8b14c76f4ddd8",
        "Apache-2.0",
    ),
    "movenet_multipose.onnx": RemoteModel(
        "https://raw.githubusercontent.com/Kazuhito00/MoveNet-Python-Example/main/onnx/"
        "movenet_multipose_lightning_1.onnx",
        "61c25a6fc887b0e8d14517c3d66fdaf36c0e7a7ec0d50f74ed41a32ca1485184",
        "Apache-2.0",
    ),
    "yunet.onnx": RemoteModel(
        "https://raw.githubusercontent.com/ShiqiYu/libfacedetection.train/master/onnx/yunet_n_320_320.onnx",
        "81dbde155e982455488235acb8ec2dec5d647edf7cf7080d33e4abb69b93a0d2",
        "BSD-3-Clause",
    ),
}


def cache_dir() -> Path:
    return Path(os.getenv("AI_PROJECTS_CACHE", Path.home() / ".cache" / "ai-projects"))


def model_path(name: str) -> Path:
    """Return the local path of a model, downloading and checking it on first use."""
    model = REGISTRY[name]
    path = cache_dir() / name
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as partial:
        temporary = Path(partial.name)
        try:
            with urllib.request.urlopen(model.url, timeout=60) as response:
                while block := response.read(1 << 20):
                    digest.update(block)
                    partial.write(block)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    if digest.hexdigest() != model.sha256:
        temporary.unlink()
        raise RuntimeError(f"{name} does not match its expected checksum and was discarded.")
    temporary.replace(path)
    return path


def download_all() -> None:
    for name in REGISTRY:
        print(f"{name}: {model_path(name)}")


if __name__ == "__main__":
    download_all()
