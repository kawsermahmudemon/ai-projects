import numpy as np
import pytest
from tinygpt import filtered, generate, next_distribution, tokenizer
from tinygpt.bpe import Tokenizer

from shared import InputError, softmax

TEXTS = ["", " ", "To be, or not to be", "a\n\n  b\t", "আমি বাংলায় গান গাই", "🙂 emoji", "x_1 = 42; café", "\u200b"]


@pytest.mark.parametrize("text", TEXTS)
def test_tokenizer_round_trip(text: str) -> None:
    assert tokenizer().decode(tokenizer().encode(text)) == text


def test_tokenizer_learns_the_most_common_pair_first() -> None:
    codec = Tokenizer.train("ab ab ab ab cd", 257)
    assert codec.merges == [(ord("a"), ord("b"))]
    assert codec.encode("ab") == [256]


def test_tokenizer_survives_saving(tmp_path) -> None:
    codec = Tokenizer.train("the cat and the hat and the bat", 270)
    codec.save(tmp_path / "t.json")
    assert Tokenizer.load(tmp_path / "t.json").encode("the hat") == codec.encode("the hat")


def test_filters() -> None:
    logits = np.log(np.array([0.5, 0.3, 0.15, 0.05]))
    np.testing.assert_allclose(filtered(logits, 1, 0, 1), [0.5, 0.3, 0.15, 0.05])
    np.testing.assert_allclose(filtered(logits, 1, 2, 1), [0.625, 0.375, 0, 0])
    np.testing.assert_allclose(filtered(logits, 1, 0, 0.7), [0.625, 0.375, 0, 0])
    np.testing.assert_allclose(filtered(logits, 0, 0, 1), [1, 0, 0, 0])
    assert filtered(logits, 0.5, 0, 1)[0] > 0.5 > filtered(logits, 2, 0, 1)[0]


def test_model_learned_the_format_of_a_play() -> None:
    """After a speaker's name and colon, a line break is by far the most likely token."""
    codec = tokenizer()
    probabilities = softmax(next_distribution(codec.encode("First Citizen:\nWe are poor.\n\nMENENIUS:")))
    assert codec.token_text(int(probabilities.argmax())) == "\n"
    assert probabilities.max() > 0.8


def test_generation_is_repeatable_and_accepts_long_prompts() -> None:
    first = [t.text for t in generate("ROMEO:", 12, seed=4)]
    assert first == [t.text for t in generate("ROMEO:", 12, seed=4)]
    assert len(first) == 12
    assert len(list(generate("word " * 400, 3))) == 3
    assert len(list(generate("", 2, temperature=0))) == 2


@pytest.mark.parametrize("bad", [{"max_new_tokens": 0}, {"temperature": -1}, {"top_p": 0}, {"top_k": -1}])
def test_bad_settings_fail_before_streaming(bad: dict) -> None:
    with pytest.raises(InputError):
        generate("x", **bad)
