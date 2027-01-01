# Digits

A convolutional network that reads handwritten digits and shows why it chose each answer.

| | |
| --- | --- |
| Test accuracy | 99.64% on 10,000 MNIST digits (36 mistakes) |
| Size | 72,666 parameters, 0.3 MB |
| Data | 55,000 digits for training, 5,000 for validation |

## Use it

```bash
python -m digits photo.jpg
```

```python
from PIL import Image
from digits import predict

result = predict(Image.open("photo.jpg"))
result.digit, result.probabilities, result.evidence
```

## How it works

**Getting real drawings right.** Models with 99% on MNIST often fail on real drawings, because MNIST digits are white on
black, fill a 20 by 20 box and are centred by mass. `normalise` brings any input into that form. During training the
digits are also rotated, stretched, slanted and shifted at random.

**Explaining the answer.** The last layers are global average pooling and a single linear layer. The score of a digit is
therefore exactly the average of a 14 by 14 map plus a constant, and that map is what the app shows. It is not an
approximation, and a test checks that the numbers add up.

## Train it

```bash
pip install -e ".[train]"
python -m digits.train --epochs 10
```

This takes about 15 minutes on two CPU cores. The network with the best validation score is kept and then tested once.

## Limits

It expects one digit on a plain background. It always answers with a digit, even if you draw a letter or a cat.
