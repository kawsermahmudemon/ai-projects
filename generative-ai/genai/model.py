"""A compact class-conditional U-Net that predicts the flow-matching velocity field."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class ResBlock(nn.Module):
    """Residual block whose activations are scaled and shifted by the condition vector."""

    def __init__(self, inputs: int, outputs: int, condition: int) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(8, inputs)
        self.conv1 = nn.Conv2d(inputs, outputs, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, outputs, affine=False)
        self.conv2 = nn.Conv2d(outputs, outputs, 3, padding=1)
        self.condition = nn.Linear(condition, outputs * 2)
        self.skip = nn.Conv2d(inputs, outputs, 1) if inputs != outputs else nn.Identity()
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.condition(c)[:, :, None, None].chunk(2, dim=1)
        h = self.conv2(F.silu(self.norm2(h) * (1 + scale) + shift))
        return self.skip(x) + h


class SelfAttention(nn.Module):
    """Single-head attention over the 7x7 bottleneck."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm = nn.GroupNorm(8, channels)
        self.qkv = nn.Conv2d(channels, channels * 3, 1)
        self.out = nn.Conv2d(channels, channels, 1)
        self.scale = channels**-0.5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(b, 3, c, h * w).unbind(1)
        attention = torch.softmax(q.transpose(1, 2) @ k * self.scale, dim=-1)
        return x + self.out((v @ attention.transpose(1, 2)).reshape(b, c, h, w))


class FlowUNet(nn.Module):
    """U-Net with three resolutions: 28x28, 14x14 and 7x7."""

    def __init__(self, classes: int = 20, width: int = 32, condition: int = 128) -> None:
        super().__init__()
        self.null_class = classes
        w1, w2, w3 = width, width * 2, width * 3
        self.register_buffer("frequencies", torch.exp(torch.linspace(0, math.log(1000), 32)))
        self.time = nn.Sequential(nn.Linear(64, condition), nn.SiLU(), nn.Linear(condition, condition))
        self.label = nn.Embedding(classes + 1, condition)
        self.stem = nn.Conv2d(1, w1, 3, padding=1)
        self.down1 = ResBlock(w1, w1, condition)
        self.pool1 = nn.Conv2d(w1, w2, 3, stride=2, padding=1)
        self.down2 = ResBlock(w2, w2, condition)
        self.pool2 = nn.Conv2d(w2, w3, 3, stride=2, padding=1)
        self.mid1 = ResBlock(w3, w3, condition)
        self.attention = SelfAttention(w3)
        self.mid2 = ResBlock(w3, w3, condition)
        self.up2 = ResBlock(w3 + w2, w2, condition)
        self.up1 = ResBlock(w2 + w1, w1, condition)
        self.norm = nn.GroupNorm(8, w1)
        self.out = nn.Conv2d(w1, 1, 3, padding=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x: torch.Tensor, t: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
        angles = t[:, None] * self.frequencies[None]
        c = F.silu(self.time(torch.cat([angles.sin(), angles.cos()], dim=1)) + self.label(label))
        h1 = self.down1(self.stem(x), c)
        h2 = self.down2(self.pool1(h1), c)
        h = self.mid2(self.attention(self.mid1(self.pool2(h2), c)), c)
        h = self.up2(torch.cat([F.interpolate(h, scale_factor=2.0, mode="nearest"), h2], dim=1), c)
        h = self.up1(torch.cat([F.interpolate(h, scale_factor=2.0, mode="nearest"), h1], dim=1), c)
        return self.out(F.silu(self.norm(h)))
