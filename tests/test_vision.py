import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from vision import MODES, models

STATIC = Path(__file__).parents[1] / "studio" / "static"


def photo(name: str) -> np.ndarray:
    return np.asarray(Image.open(STATIC / name).convert("RGB"))


def test_classifier_names_the_dog() -> None:
    result = MODES["explain"][1](photo("sample-dog.jpg"))
    assert result.findings[0]["label"] == "Samoyed" and result.findings[0]["score"] > 0.8


@pytest.mark.download
def test_objects() -> None:
    assert MODES["objects"][1](photo("sample-dog.jpg")).findings[0]["label"] == "dog"
    box = MODES["objects"][1](photo("sample-astronaut.jpg")).findings[0]
    assert box["label"] == "person" and box["box"][0] < 60 and box["box"][3] > 480


@pytest.mark.download
def test_faces_are_really_hidden() -> None:
    image = photo("sample-astronaut.jpg")
    result = MODES["anonymise"][1](image)
    assert result.findings
    assert MODES["anonymise"][1](result.image).findings == []
    np.testing.assert_array_equal(result.image[300:], image[300:])  # the rest stays untouched


@pytest.mark.download
def test_pose_finds_the_shoulders() -> None:
    findings = MODES["pose"][1](photo("sample-astronaut.jpg")).findings
    assert len(findings) == 1 and findings[0]["keypoints"] >= 5


@pytest.mark.download
def test_cutout_clears_the_background_and_keeps_the_subject() -> None:
    image = photo("sample-astronaut.jpg")
    result = MODES["cutout"][1](image).image
    assert result[5:40, 330:380].mean() > 245
    assert np.abs(result[90:130, 200:240].astype(int) - image[90:130, 200:240]).mean() < 8


@pytest.mark.download
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("shape", [(40, 300, 3), (300, 40, 3), (1, 1, 3), (480, 640, 3)])
def test_every_mode_accepts_any_shape(mode: str, shape: tuple[int, ...]) -> None:
    for image in (np.zeros(shape, np.uint8), np.random.default_rng(0).integers(0, 256, shape, np.uint8)):
        before = image.copy()
        result = MODES[mode][1](image)
        assert result.image.shape == shape and result.image.dtype == np.uint8
        np.testing.assert_array_equal(image, before)


def test_tampered_download_is_discarded(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("AI_PROJECTS_CACHE", str(tmp_path))
    monkeypatch.setattr(models.urllib.request, "urlopen", lambda *_, **__: io.BytesIO(b"something else"))
    with pytest.raises(RuntimeError, match="checksum"):
        models.model_path("yunet.onnx")
    assert list(tmp_path.iterdir()) == []
