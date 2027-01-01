"""Train the digit classifier, evaluate it once on the test set and export to ONNX.

python -m digits.train --epochs 12
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .data import load_mnist
from .model import DigitNet

ARTIFACTS = Path(__file__).parent / "artifacts"


def augment(batch: torch.Tensor) -> torch.Tensor:
    """Random rotation, scale, shear and shift, so hand-drawn input is less of a surprise."""
    n = batch.shape[0]
    angle = (torch.rand(n) - 0.5) * 2 * math.radians(15)
    scale = 1 + (torch.rand(n) - 0.5) * 0.35
    shear = (torch.rand(n) - 0.5) * 0.3
    cos, sin = torch.cos(angle) / scale, torch.sin(angle) / scale
    theta = torch.zeros(n, 2, 3)
    theta[:, 0, 0], theta[:, 0, 1] = cos, -sin + shear
    theta[:, 1, 0], theta[:, 1, 1] = sin, cos
    theta[:, :, 2] = (torch.rand(n, 2) - 0.5) * 0.25
    grid = F.affine_grid(theta, list(batch.shape), align_corners=False)
    return F.grid_sample(batch, grid, align_corners=False)


@torch.no_grad()
def predict(model: nn.Module, x: torch.Tensor) -> np.ndarray:
    model.eval()
    return torch.cat([model(part)[0].argmax(1) for part in x.split(1000)]).numpy()


def export(model: nn.Module, path: Path) -> None:
    model.eval()
    torch.onnx.export(
        model,
        (torch.zeros(1, 1, 28, 28),),
        str(path),
        input_names=["image"],
        output_names=["logits", "cams"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}, "cams": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--data", type=Path, default=Path("data/mnist"))
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    x_all, y_all, x_test, y_test = load_mnist(args.data)
    order = torch.randperm(len(x_all), generator=torch.Generator().manual_seed(args.seed))
    images = torch.tensor(x_all, dtype=torch.float32).unsqueeze(1) / 255
    labels = torch.tensor(y_all, dtype=torch.long)
    train_idx, val_idx = order[5000:], order[:5000]

    model = DigitNet()
    optimiser = torch.optim.AdamW(model.parameters(), weight_decay=1e-2)
    steps = math.ceil(len(train_idx) / args.batch_size) * args.epochs
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, max_lr=6e-3, total_steps=steps)
    best, history, started = 0.0, [], time.time()
    checkpoint = args.data / "digitnet.pt"

    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for idx in train_idx[torch.randperm(len(train_idx))].split(args.batch_size):
            loss = F.cross_entropy(model(augment(images[idx]))[0], labels[idx], label_smoothing=0.05)
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            optimiser.step()
            schedule.step()
            total += loss.item() * len(idx)
        accuracy = float((predict(model, images[val_idx]) == y_all[val_idx.numpy()]).mean())
        history.append({"epoch": epoch, "loss": total / len(train_idx), "val_accuracy": accuracy})
        print(json.dumps(history[-1]), f"{time.time() - started:.0f}s", flush=True)
        if accuracy >= best:
            best = accuracy
            torch.save(model.state_dict(), checkpoint)

    model.load_state_dict(torch.load(checkpoint))
    predicted = predict(model, torch.tensor(x_test, dtype=torch.float32).unsqueeze(1) / 255)
    confusion = np.zeros((10, 10), dtype=int)
    np.add.at(confusion, (y_test, predicted), 1)
    metrics = {
        "dataset": "MNIST (55,000 train / 5,000 validation / 10,000 test)",
        "parameters": sum(p.numel() for p in model.parameters()),
        "validation_accuracy": best,
        "test_accuracy": float((predicted == y_test).mean()),
        "test_errors": int((predicted != y_test).sum()),
        "confusion_matrix": confusion.tolist(),
        "history": history,
    }
    ARTIFACTS.mkdir(exist_ok=True)
    export(model, ARTIFACTS / "digitnet.onnx")
    (ARTIFACTS / "metrics.json").write_text(json.dumps(metrics, indent=1) + "\n")
    print("test accuracy", metrics["test_accuracy"])


if __name__ == "__main__":
    main()
