"""Baseline LightCNN-29 with Max-Feature-Map (MFM) activations for LFCC inputs."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MaxFeatureMap2D(nn.Module):
    """Competitive activation: splits 2C channels and keeps element-wise max(x1, x2).

    Why MFM instead of ReLU: MFM acts as a learned feature selector that suppresses
    noisy or uninformative channels, which is effective against vocoder artifacts.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c = x.size(1) // 2
        x1, x2 = x[:, :c], x[:, c:]
        return torch.maximum(x1, x2)


class MFMConv2d(nn.Module):
    """2D convolution producing 2*out_channels followed by BatchNorm and MFM."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels,
            out_channels * 2,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_channels * 2)
        self.mfm = MaxFeatureMap2D()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mfm(self.bn(self.conv(x)))


class ResBlockMFM(nn.Module):
    """Residual block using two MFMConv2d layers."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = MFMConv2d(channels, channels, kernel_size=3, padding=1)
        self.conv2 = MFMConv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv2(self.conv1(x))


class LightCNN29(nn.Module):
    """LightCNN-style backbone adapted for [B, 3, 20, T] LFCC tensors.

    Uses at most 3 frequency pooling steps (20 -> 10 -> 5 -> 2) before global
    AdaptiveAvgPool2d((1, 1)) so the 20 cepstral bins never collapse prematurely.
    """

    def __init__(self, in_channels: int = 3, embedding_dim: int = 128) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            MFMConv2d(in_channels, 48, kernel_size=5, padding=2),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.stage1 = nn.Sequential(
            ResBlockMFM(48),
            MFMConv2d(48, 96, kernel_size=3, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.stage2 = nn.Sequential(
            ResBlockMFM(96),
            MFMConv2d(96, 192, kernel_size=3, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.stage3 = nn.Sequential(
            ResBlockMFM(192),
            MFMConv2d(192, 128, kernel_size=3, padding=1),
            ResBlockMFM(128),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.proj = nn.Linear(128, embedding_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return L2-normalized [B, embedding_dim] embedding."""
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.pool(x).flatten(1)
        return F.normalize(self.proj(x), p=2, dim=-1)
