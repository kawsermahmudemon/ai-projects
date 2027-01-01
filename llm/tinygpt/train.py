"""Train the tokenizer and the language model on Tiny Shakespeare, then export to ONNX.

python -m tinygpt.train --steps 4000
"""

from __future__ import annotations

import argparse
import json
import math
import time
import urllib.request
from dataclasses import asdict
from pathlib import Path

import torch
from torch.nn import functional as F

from .bpe import Tokenizer
from .model import Config, TinyGPT

ARTIFACTS = Path(__file__).parent / "artifacts"
CORPUS_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


def load_corpus(path: Path) -> str:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(CORPUS_URL, timeout=60) as response:
            path.write_bytes(response.read())
    return path.read_text(encoding="utf-8")


class LastStep(torch.nn.Module):
    """Serving only needs the logits of the final position."""

    def __init__(self, model: TinyGPT) -> None:
        super().__init__()
        self.model = model

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.model(ids)[:, -1]


def export(model: TinyGPT, path: Path) -> None:
    model.eval()
    torch.onnx.export(
        LastStep(model),
        (torch.zeros(1, 16, dtype=torch.long),),
        str(path),
        input_names=["ids"],
        output_names=["logits"],
        dynamic_axes={"ids": {0: "batch", 1: "time"}, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )


@torch.no_grad()
def evaluate(model: TinyGPT, data: torch.Tensor) -> float:
    """Mean loss over the whole split, in consecutive non-overlapping windows."""
    model.eval()
    size = model.config.context
    count = (len(data) - 1) // size
    x = data[: count * size].view(count, size)
    y = data[1 : count * size + 1].view(count, size)
    total = 0.0
    for xb, yb in zip(x.split(32), y.split(32), strict=True):
        total += F.cross_entropy(model(xb).flatten(0, 1), yb.flatten()).item() * len(xb)
    model.train()
    return total / count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--corpus", type=Path, default=Path("data/llm/shakespeare.txt"))
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    text = load_corpus(args.corpus)
    first, second = int(0.9 * len(text)), int(0.95 * len(text))
    config = Config()
    tokenizer = Tokenizer.train(text[:first], config.vocab_size)
    ARTIFACTS.mkdir(exist_ok=True)
    tokenizer.save(ARTIFACTS / "tokenizer.json")
    train, val, test = (
        torch.tensor(tokenizer.encode(part)) for part in (text[:first], text[first:second], text[second:])
    )
    print(f"tokens: train {len(train):,} val {len(val):,} test {len(test):,}", flush=True)

    model = TinyGPT(config)
    decay = [p for p in model.parameters() if p.ndim > 1]
    other = [p for p in model.parameters() if p.ndim <= 1]
    optimiser = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.1}, {"params": other, "weight_decay": 0.0}], betas=(0.9, 0.99)
    )
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, args.lr, total_steps=args.steps, pct_start=0.05)
    best, history, started = math.inf, [], time.time()
    checkpoint = args.corpus.parent / "tinygpt.pt"
    window = torch.arange(config.context)

    for step in range(1, args.steps + 1):
        idx = torch.randint(len(train) - config.context - 1, (args.batch_size, 1)) + window
        loss = F.cross_entropy(model(train[idx]).flatten(0, 1), train[idx + 1].flatten())
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimiser.step()
        schedule.step()
        if step % 200 == 0 or step == args.steps:
            validation = evaluate(model, val)
            history.append({"step": step, "train_loss": loss.item(), "val_loss": validation})
            print(json.dumps(history[-1]), f"{time.time() - started:.0f}s", flush=True)
            if validation < best:
                best = validation
                torch.save(model.state_dict(), checkpoint)

    model.load_state_dict(torch.load(checkpoint))
    test_loss = evaluate(model, test)
    metrics = {
        "dataset": "Tiny Shakespeare, split 90/5/5 by position",
        "config": asdict(config),
        "parameters": sum(p.numel() for p in model.parameters()),
        "validation_loss": best,
        "test_loss": test_loss,
        "test_perplexity": math.exp(test_loss),
        "test_bits_per_byte": test_loss / math.log(2) * len(test) / len(text[second:].encode()),
        "history": history,
    }
    export(model, ARTIFACTS / "tinygpt.onnx")
    (ARTIFACTS / "metrics.json").write_text(json.dumps(metrics, indent=1) + "\n")
    print("test loss", test_loss)


if __name__ == "__main__":
    main()
