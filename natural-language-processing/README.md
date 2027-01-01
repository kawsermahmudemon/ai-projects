# Text

Reads English text and finds its mood, topic, names, key sentences and keywords.

| Task | Method | Result on the test set |
| --- | --- | --- |
| Mood | Linear model on words and word pairs | 81.4% on SST-2 (VADER, a rule-based tool, gets 66.4%) |
| Topic | The same method, four news topics | 92.4% on AG News |
| Names, places, dates | spaCy `en_core_web_sm` | Pretrained |
| Key sentences, keywords | TextRank | Not trained |

## Use it

```bash
python -m textlab sentiment "The plot is thin but the acting is wonderful"
python -m textlab summary < article.txt
```

## How it works

**Mood and topic.** Each text becomes a list of its words and neighbouring pairs, weighted by TF-IDF. Pairs let the model
treat "not good" differently from "good". Because the model is linear, every word has a measurable effect on the result,
and the app colours the words by it.

At serving time the models run on NumPy alone and are stored as plain arrays (0.7 MB each). Unlike a pickle, such a file
cannot run code when it is opened.

**Key sentences.** Sentences that share important words are linked, and PageRank finds the most central ones. A sentence
that mostly repeats a chosen one is skipped.

## Train it

```bash
pip install -e ".[train]"
python -m textlab.train
```

This takes about two minutes. The regularisation strength is chosen on development data.

## Limits

- The mood model learned from film reviews. It is weaker on other subjects and misses irony. It also reads "not bad at
  all" as negative, because "bad" outweighs the pair "not bad".
- The name finder is the small spaCy model. It makes mistakes, especially with South Asian names and places.
- All parts except the sentence splitter expect English. For text without a single known word the app says that it cannot
  tell.
