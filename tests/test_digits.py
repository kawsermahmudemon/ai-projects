from pathlib import Path

import numpy as np
import pytest
from digits import ARTIFACTS, normalise, predict
from PIL import Image, ImageDraw

from shared import InputError, onnx_session, read_image

SAMPLES = np.load(Path(__file__).parent / "data" / "mnist_test_200.npz")


def drawing(ink: int, paper: int, size: tuple[int, int] = (300, 220), offset: int = 0) -> Image.Image:
    """A hand-drawn 7, far from the MNIST format."""
    image = Image.new("L", size, paper)
    points = [(40 + offset, 30), (120 + offset, 30), (75 + offset, 170)]
    ImageDraw.Draw(image).line(points, fill=ink, width=14, joint="curve")
    return image


def test_accuracy_on_real_test_digits() -> None:
    answers = [predict(Image.fromarray(image)).digit for image in SAMPLES["images"]]
    assert np.mean(answers == SAMPLES["labels"]) >= 0.98


@pytest.mark.parametrize(("ink", "paper"), [(0, 255), (255, 0), (60, 200)])
@pytest.mark.parametrize("offset", [0, 150])
def test_ink_colour_and_position_do_not_matter(ink: int, paper: int, offset: int) -> None:
    assert predict(drawing(ink, paper, offset=offset)).digit == 7


def test_normalised_digit_is_centred_and_fits() -> None:
    canvas = normalise(drawing(0, 255))
    rows, cols = np.nonzero(canvas)
    assert canvas.shape == (28, 28)
    assert max(np.ptp(rows), np.ptp(cols)) < 20
    assert abs((canvas.sum(axis=0) @ np.arange(28)) / canvas.sum() - 13.5) <= 1


def test_evidence_adds_up_to_the_answer() -> None:
    """The map must be a true decomposition: its mean and the logit differ only by a constant bias."""
    session = onnx_session(ARTIFACTS / "digitnet.onnx")
    batch = SAMPLES["images"][:20, None].astype(np.float32) / 255
    logits, cams = session.run(None, {"image": batch})
    bias = logits - cams.mean(axis=(2, 3))
    np.testing.assert_allclose(bias, np.broadcast_to(bias[0], bias.shape), atol=1e-3)


@pytest.mark.parametrize("shade", [0, 128, 255])
def test_blank_image_is_refused(shade: int) -> None:
    with pytest.raises(InputError, match="empty"):
        predict(Image.new("L", (100, 100), shade))


@pytest.mark.parametrize("payload", [b"", b"not an image", b"\x89PNG\r\n\x1a\n broken", b"GIF89a"])
def test_unreadable_files_are_refused(payload: bytes) -> None:
    with pytest.raises(InputError):
        read_image(payload)
