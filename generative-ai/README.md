# Image maker

A generative model, trained from scratch, that turns random noise into pictures of digits and clothes.

| | |
| --- | --- |
| Size | 843,681 parameters |
| Data | 120,000 pictures from MNIST and Fashion-MNIST, 20 classes, 28 by 28 pixels |
| Check | 99.6% of 800 generated digits are recognised as the right digit by the [Digits](../deep-learning/) network |

![Generated pictures, digits on the left and clothes on the right](samples.png)

## Use it

```bash
python -m genai image --label sneaker --out sneakers.png
python -m genai text --prompt "To be"
```

## How it works

**Flow matching.** Take a picture and some noise and draw a straight line between them. The network sees a random point on
that line and learns which direction leads to the picture. To create something new, start at pure noise and follow the
predicted direction in small steps. The sampler uses Heun's method, which looks ahead once per step and so needs fewer
steps than the simplest solver.

**Following the label.** In training, one label in ten is hidden, so the network also learns what pictures look like in
general. When sampling, the difference between "a sneaker" and "any picture" is amplified. This is called
classifier-free guidance. High values give clearer but less varied pictures.

**The network** is a U-Net with residual blocks at three sizes and attention at the smallest one.

`genai/markov.py` holds a second, much simpler generator: a Markov chain that writes text by looking only at the last
few words. The [Writer](../llm/) project shows what a neural network does with the same task.

## Train it

```bash
pip install -e ".[train]"
python -m genai.train --steps 7000
python -m genai.evaluate
```

Training takes about two hours on two CPU cores.

## Limits

It knows 20 kinds of small grey pictures and does not understand text prompts. Prompt-driven models are thousands of
times larger. The purpose here is to show the complete method in code that is short enough to read.
