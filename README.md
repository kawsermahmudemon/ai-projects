# AI Projects

[![CI](https://github.com/kawsermahmudemon/ai-projects/actions/workflows/ci.yml/badge.svg)](https://github.com/kawsermahmudemon/ai-projects/actions/workflows/ci.yml)

Seven working AI projects behind one web app. Draw a digit and a network reads it, turn on your camera and it finds
objects and poses, watch pictures appear out of noise, or upload a spreadsheet and get a tested model back.

**[Open the live app](https://emon-ai-projects.vercel.app)**

Everything runs on an ordinary CPU, without API keys and without sending your files to another service.

![The front page: a drawing pad on the left, the recognised digit on the right](.github/screenshot.png)

## The projects

| Project | What it does | Result on data it never saw |
| --- | --- | --- |
| [Digits](deep-learning/) | Reads handwriting and shows which strokes counted | 99.64% of 10,000 MNIST test digits |
| [Image maker](generative-ai/) | Turns noise into digits and clothes with flow matching | 99.6% of its digits are read correctly by the Digits network |
| [Writer](llm/) | A GPT with its own tokenizer, both written from scratch | Perplexity 31 on unseen Shakespeare, vocabulary of 1,024 |
| [Text](natural-language-processing/) | Mood, topic, names, key sentences and keywords | Topics 92.4%, mood 81.4% (rule-based baseline: 66.4%) |
| [Tables](machine-learning/) | Trains and compares models on any CSV file | Titanic: 81.0% (always guessing the majority: 61.5%) |
| [Vision](computer-vision/) | Eight camera modes: objects, pose, hidden faces, background blur and more | Uses pretrained models |
| [Chat](ai-chatbot/) | Answers from your documents in English or Bangla and quotes the source | Uses no trained model |

The first four are trained in this repository. Each folder explains its method, how to retrain it and what it cannot do.

## Run it

You need Python 3.11 or newer.

```bash
git clone https://github.com/kawsermahmudemon/ai-projects.git
cd ai-projects
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e .
ai-studio
```

Open http://localhost:8000. The API reference is at http://localhost:8000/docs.

The Vision page downloads about 60 MB of models the first time you use it. To fetch them in advance, run
`python -m vision.models`.

With Docker:

```bash
docker build -t ai-projects .
docker run --rm -p 8000:8000 ai-projects
```

On Vercel, import the repository and set the environment variable `VERCEL_SUPPORT_LARGE_FUNCTIONS=1`, because the models
and libraries are larger than the default limit. `vercel.json` and `studio/vercel.py` contain the rest.

Every project also has a command line:

```bash
python -m digits photo.jpg
python -m genai image --label sneaker
python -m tinygpt "ROMEO:"
python -m textlab sentiment "The food was great but the service was slow"
python -m automl train table.csv --target price
python -m vision webcam
python -m chatbot --document report.pdf
```

`python -m vision webcam` opens a window, so it needs the desktop build of OpenCV:
`pip uninstall opencv-python-headless`, then `pip install opencv-python`.

## How it is built

```
ai-chatbot/                   chatbot/   search, documents, optional language model
computer-vision/              vision/    model registry, inference, effects
deep-learning/                digits/    network, training, class activation maps
generative-ai/                genai/     U-Net, flow matching, sampler, Markov chain
llm/                          tinygpt/   byte-pair encoding, transformer, sampling
machine-learning/             automl/    leak-free training, reports
natural-language-processing/  textlab/   linear models, TextRank, entities
shared/                       ONNX sessions and safe image decoding
studio/                       web server and interface
tests/
```

- **Training and serving are separate.** Models are trained with PyTorch and exported to ONNX. The app itself needs
  only ONNX Runtime and NumPy to run them, which keeps installation small.
- **Published numbers come from code.** Training writes `artifacts/metrics.json`, and the interface reads that file.
  Settings are chosen on validation data. The test set is used once, at the end.
- **Uploads are treated as hostile.** Files are limited in size and decoded in memory. Text models are stored as plain
  arrays, not pickles. Requests are rate-limited, and a strict content security policy blocks foreign scripts.
- **The server remembers nothing.** Chats and documents stay in the visitor's browser and are sent along with each
  question. Training is repeatable, so a model can be rebuilt from its table at any time. This keeps visitors apart and
  lets the app run on any number of servers.

## Settings

All of them are optional environment variables.

| Variable | Default | Meaning |
| --- | --- | --- |
| `HOST`, `PORT` | `127.0.0.1`, `8000` | Address of the web server |
| `RATE_LIMIT` | `240` | API writes per minute and visitor, `0` for no limit |
| `MAX_UPLOAD_MB` | `10` | Largest request in megabytes |
| `CLIENT_IP_HEADER` | not set | Header with the visitor's address, such as `x-real-ip` |
| `FRAME_ANCESTORS` | `'none'` | Sites that may show the app in a frame |
| `ONNX_THREADS` | `0` | Threads per model, `0` lets ONNX Runtime decide |
| `AI_PROJECTS_CACHE` | `~/.cache/ai-projects` | Folder for downloaded models |
| `CHATBOT_LLM_URL`, `CHATBOT_LLM_MODEL`, `CHATBOT_LLM_KEY` | not set | [Language model for the chatbot](ai-chatbot/#answers-written-by-a-language-model) |

Behind a reverse proxy, set `CLIENT_IP_HEADER`, or all visitors share one rate limit. Use only a header that your proxy
always overwrites, because visitors can send any header themselves.

## Development

```bash
pip install -e ".[dev]"
ruff check . && ruff format .
pytest                      # add -m "not download" to skip tests that need the vision models
pip install -e ".[train]"   # PyTorch and friends, only for retraining
```

## Credits

The code is under the [MIT License](LICENSE). It builds on work by others:

- Models: [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX), [U2-Net](https://github.com/xuebinqin/U-2-Net),
  [MoveNet](https://www.tensorflow.org/hub/tutorials/movenet) and MobileNetV2 weights from
  [timm](https://github.com/huggingface/pytorch-image-models) (all Apache-2.0),
  [YuNet](https://github.com/ShiqiYu/libfacedetection.train) (BSD-3-Clause) and
  [spaCy's English model](https://github.com/explosion/spacy-models) (MIT)
- Data: MNIST, [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist), Tiny Shakespeare, SST-2, AG News
  (free for non-commercial use), Titanic, Iris and the diabetes study by Efron and others
- Fonts: Bricolage Grotesque and Hind Siliguri (SIL Open Font License)
- Photos: the dog comes from [PyTorch Hub](https://github.com/pytorch/hub), and the astronaut Eileen Collins from NASA
