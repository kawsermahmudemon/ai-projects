"""Train the image generator with conditional flow matching and export it to ONNX.

    python -m genai.train --steps 9000

The network learns the velocity ``image - noise`` along the straight path
``x_t = (1 - t) * noise + t * image``. Labels are dropped 10% of the time so that
classifier-free guidance is available when sampling.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import torch
from torch import nn

from .data import load
from .model import FlowUNet

ARTIFACTS = Path(__file__).parent / "artifacts"


def export(model: nn.Module, path: Path) -> None:
    model.eval()
    example = (torch.zeros(2, 1, 28, 28), torch.zeros(2), torch.zeros(2, dtype=torch.long))
    torch.onnx.export(
        model,
        example,
        str(path),
        input_names=["x", "t", "label"],
        output_names=["velocity"],
        dynamic_axes={name: {0: "batch"} for name in ("x", "t", "label", "velocity")},
        opset_version=17,
        dynamo=False,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=9000)
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--data", type=Path, default=Path("data/genai"))
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    raw_images, raw_labels = load(args.data)
    images = torch.from_numpy(raw_images.copy())
    labels = torch.from_numpy(raw_labels)
    model = FlowUNet()
    average = copy.deepcopy(model).requires_grad_(False)
    optimiser = torch.optim.AdamW(model.parameters(), weight_decay=1e-3)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, 2e-3, total_steps=args.steps, pct_start=0.05)
    started, running, history = time.time(), 0.0, []

    for step in range(1, args.steps + 1):
        idx = torch.randint(len(images), (args.batch_size,))
        target = images[idx].unsqueeze(1).float() / 127.5 - 1
        label = labels[idx].clone()
        label[torch.rand(len(idx)) < 0.1] = model.null_class
        noise = torch.randn_like(target)
        t = torch.sigmoid(torch.randn(len(idx)))
        mixed = noise + t[:, None, None, None] * (target - noise)
        loss = nn.functional.mse_loss(model(mixed, t, label), target - noise)
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimiser.step()
        schedule.step()
        decay = min(0.999, step / (step + 10))
        with torch.no_grad():
            for slow, fast in zip(average.parameters(), model.parameters(), strict=True):
                slow.lerp_(fast, 1 - decay)
        running += loss.item()
        if step % 250 == 0:
            history.append({"step": step, "loss": running / 250})
            running = 0.0
            print(json.dumps(history[-1]), f"{time.time() - started:.0f}s", flush=True)
        if step % 1000 == 0 or step == args.steps:
            ARTIFACTS.mkdir(exist_ok=True)
            export(copy.deepcopy(average), ARTIFACTS / "flow_unet.onnx")

    metrics = {
        "dataset": "MNIST + Fashion-MNIST training sets (120,000 images, 20 classes)",
        "parameters": sum(p.numel() for p in model.parameters()),
        "steps": args.steps,
        "batch_size": args.batch_size,
        "history": history,
    }
    (ARTIFACTS / "metrics.json").write_text(json.dumps(metrics, indent=1) + "\n")


if __name__ == "__main__":
    main()
