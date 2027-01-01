# Writer

A small GPT: tokenizer, transformer, training loop and sampling, all written from scratch.

| | |
| --- | --- |
| Size | 1,973,376 parameters: 4 layers, 6 heads, width 192 |
| Data | Tiny Shakespeare, 1.1 MB: 90% for training, 5% for validation, 5% for testing |
| Test loss | 3.42 per token (perplexity 31, 2.22 bits per byte) |

## Use it

```bash
python -m tinygpt "ROMEO:" --temperature 0.8
```

A sample, exactly as the model wrote it (`--seed 1`):

```
ROMEO:
How wilt thou be sworn?

ROMEO:
I will, my lord.

ROMEO:
Well, I pray thee, farewell; hie thee, good night.
```

## How it works

**Tokenizer** (`bpe.py`). Byte-pair encoding starts from the 256 possible bytes and keeps merging the most frequent pair
until there are 1,024 tokens. Unknown characters fall back to bytes, so any text survives a round trip, Bangla and emoji
included.

**Model** (`model.py`). A decoder-only transformer with rotary position embeddings, normalisation before each layer, and
input and output embeddings that share their weights.

**Sampling** (`__init__.py`). Temperature, top-k and top-p. The web page colours each token by how unsure the model was
and shows what else it considered.

## Train it

```bash
pip install -e ".[train]"
python -m tinygpt.train --steps 3000
```

This takes about an hour on two CPU cores. The version with the lowest validation loss is kept.

## Limits

One megabyte of text is enough to learn spelling, the layout of a play and a Shakespearean tone. It is not enough to
learn facts or meaning. The model reads at most 128 tokens back and cannot answer questions.
