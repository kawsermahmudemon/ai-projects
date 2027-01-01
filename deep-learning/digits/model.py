"""PyTorch definition of the digit classifier (needed for training only)."""

from __future__ import annotations

import torch
from torch import nn


def _block(inputs: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, padding=1, bias=False),
        nn.BatchNorm2d(outputs),
        nn.ReLU(inplace=True),
    )


class DigitNet(nn.Module):
    """A small CNN that ends in global average pooling.

    Because one linear layer follows the pooling, the class activation map
    ``sum_k w[c, k] * features[k]`` is an exact decomposition of the logit
    (up to the bias), so the explanation needs no gradients at serving time.
    """

    def __init__(self, classes: int = 10) -> None:
        super().__init__()
        self.features = nn.Sequential(
            _block(1, 16),
            _block(16, 16),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.1),
            _block(16, 32),
            _block(32, 32),
            _block(32, 64),
            _block(64, 64),
        )
        self.dropout = nn.Dropout(0.2)
        self.head = nn.Linear(64, classes)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.features(x)
        logits = self.head(self.dropout(features.mean(dim=(2, 3))))
        cams = torch.einsum("bkhw,ck->bchw", features, self.head.weight)
        return logits, cams
