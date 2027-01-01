import itertools

import numpy as np
import pytest
from digits import predict
from genai import CLASSES, grid, sample, sample_steps
from genai.markov import CORPUS, MarkovChain
from PIL import Image

from shared import InputError


def test_generated_digits_are_readable_by_an_independent_classifier() -> None:
    right = sum(
        predict(Image.fromarray(image)).digit == label
        for label in range(10)
        for image in sample(label, count=4, steps=12, seed=label)
    )
    assert right >= 34  # of 40


def test_same_seed_gives_same_images_and_other_seed_does_not() -> None:
    first, again, other = (sample(3, count=2, steps=4, seed=s) for s in (5, 5, 6))
    np.testing.assert_array_equal(first, again)
    assert not np.array_equal(first, other)


def test_every_step_is_reported() -> None:
    history = list(sample_steps(0, count=3, steps=5))
    assert len(history) == 6
    assert all(h.shape == (3, 28, 28) and h.dtype == np.uint8 for h in history)


@pytest.mark.parametrize("bad", [{"label": 20}, {"label": -1}, {"label": 0, "count": 0}, {"label": 0, "steps": 1}])
def test_bad_settings_are_refused(bad: dict) -> None:
    with pytest.raises(InputError):
        sample(**bad)


def test_grid_places_every_image() -> None:
    images = np.stack([np.full((28, 28), i, np.uint8) for i in range(5)])
    sheet = grid(images, columns=4, scale=1)
    assert sheet.shape == (56, 112)
    assert sheet[0, 84] == 3 and sheet[28, 0] == 4
    assert len(CLASSES) == 20


def test_markov_follows_the_corpus() -> None:
    text = "one two three four. one two five six."
    output = MarkovChain(text, order=2).generate(12, seed=1).split()
    seen = set(zip(text.split(), text.split()[1:], strict=False))
    assert len(output) == 12
    # Every pair of neighbours comes from the text, except after its very last word.
    assert all(pair in seen for pair in itertools.pairwise(output) if pair[0] != "six.")


def test_markov_keeps_the_prompt_and_is_repeatable() -> None:
    chain = MarkovChain(CORPUS.read_text(encoding="utf-8"))
    text = chain.generate(30, "To be, or", seed=3)
    assert text.startswith("To be, or ")
    assert text == chain.generate(30, "To be, or", seed=3)
    assert len(chain.generate(10, "zzz unknown words", seed=3).split()) == 10


def test_markov_needs_enough_text() -> None:
    with pytest.raises(InputError):
        MarkovChain("too short", order=2)
