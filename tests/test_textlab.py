import pytest
from textlab import classify, entities, keywords, summarise
from textlab.linear import tokenise
from textlab.summarise import split_sentences

from shared import InputError

ARTICLE = (
    "The river rose quickly after heavy rain in the hills. Farmers near the river moved their cattle to higher ground. "
    "My cousin likes tea. Heavy rain is expected to continue, so the river may flood more farms this week. "
    "Officials asked farmers to stay away from the river until the rain stops."
)


@pytest.mark.parametrize(
    ("text", "label"),
    [
        ("A wonderful film with brilliant acting", "positive"),
        ("I love this place, the food is delicious", "positive"),
        ("The service was terrible and slow", "negative"),
        ("This is not good", "negative"),
        ("আমি ভালো আছি", "unknown"),
        ("", "unknown"),
    ],
)
def test_sentiment(text: str, label: str) -> None:
    assert classify(text).label == label


@pytest.mark.parametrize(
    ("text", "label"),
    [
        ("The striker scored twice as United won the cup final", "sports"),
        ("Shares fell after the bank reported lower profits", "business"),
        ("The new microprocessor doubles the speed of the software", "science and technology"),
        ("Troops and rebels signed a ceasefire, the president said", "world"),
    ],
)
def test_topics(text: str, label: str) -> None:
    assert classify(text, "topics").label == label


def test_scores_and_reasons_are_consistent() -> None:
    result = classify("The acting is awful but the music is beautiful")
    assert sum(result.scores.values()) == pytest.approx(1)
    effects = dict(result.reasons)
    assert effects["awful"] * effects["beautiful"] < 0


def test_contractions_match_the_training_format() -> None:
    assert tokenise("It wo n't work") == tokenise("It won\u2019t work") == ["it", "won't", "work"]


def test_entities_have_correct_positions() -> None:
    text = "Rabindranath Tagore won the Nobel Prize in 1913. 🙂 He lived in Kolkata."
    found = entities(text)
    assert {"1913", "Kolkata"} <= {e["text"] for e in found}
    assert all(text[e["start"] : e["end"]] == e["text"] for e in found)


def test_summary_keeps_order_and_skips_the_odd_sentence() -> None:
    chosen = summarise(ARTICLE, 2)
    assert len(chosen) == 2 and chosen[0][0] < chosen[1][0]
    assert all("tea" not in sentence for _, sentence in chosen)
    with pytest.raises(InputError):
        summarise("Too short. Really.")


def test_sentence_splitting() -> None:
    assert split_sentences("Dr. Rahman paid 3.5 dollars. He left!") == ["Dr. Rahman paid 3.5 dollars.", "He left!"]
    assert split_sentences("সে এলো। আমি গেলাম।") == ["সে এলো।", "আমি গেলাম।"]


def test_keywords() -> None:
    words = [word for word, _ in keywords(ARTICLE)]
    assert {"river", "rain"} <= set(words[:4])
    assert keywords("the of and") == []
