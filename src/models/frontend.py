"""Waveform frontends: WavLM (SSL) and LightweightWaveformFrontEnd (offline CPU)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class WavLMFrontEnd(nn.Module):
    """WavLM-Large with layers 1–12 frozen and learnable Softmax over layers 13–24.

    Why weighted upper layers: lower SSL layers encode raw acoustics while upper
    layers capture phonetic/prosodic structure; learnable Softmax weights let the
    detector select whichever transformer layers best expose vocoder artifacts.
    """

    def __init__(self, model_name: str = "microsoft/wavlm-large") -> None:
        super().__init__()
        from transformers import AutoModel

        self.wavlm = AutoModel.from_pretrained(model_name, output_hidden_states=True)
        self.out_dim = int(self.wavlm.config.hidden_size)

        # Freeze feature extractor + lower 12 transformer layers.
        for param in self.wavlm.feature_extractor.parameters():
            param.requires_grad = False
        for layer in self.wavlm.encoder.layers[:12]:
            for param in layer.parameters():
                param.requires_grad = False

        # Learnable weights over upper 12 layers (13..24).
        self.layer_weights = nn.Parameter(torch.zeros(12))

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """Extract [B, T_ssl, 1024] representation from [B, samples] waveform."""
        outputs = self.wavlm(waveform)
        upper_states = torch.stack(outputs.hidden_states[-12:], dim=0)
        weights = F.softmax(self.layer_weights, dim=0).view(12, 1, 1, 1)
        return torch.sum(upper_states * weights, dim=0)


class LightweightWaveformFrontEnd(nn.Module):
    """5-layer strided Conv1d frontend (total stride 320) for offline CPU dev.

    Matches WavLM's 20 ms frame rate (320 samples at 16 kHz) without requiring
    pretrained HuggingFace weights or internet access.
    """

    def __init__(self, out_dim: int = 256) -> None:
        super().__init__()
        self.out_dim = out_dim
        strides = [5, 4, 4, 2, 2]  # 5 * 4 * 4 * 2 * 2 = 320
        channels = [1, 32, 64, 128, 192, out_dim]
        kernels = [11, 9, 7, 5, 5]

        layers: list[nn.Module] = []
        for i, stride in enumerate(strides):
            k = kernels[i]
            layers.extend(
                [
                    nn.Conv1d(
                        channels[i],
                        channels[i + 1],
                        kernel_size=k,
                        stride=stride,
                        padding=k // 2,
                        bias=False,
                    ),
                    nn.BatchNorm1d(channels[i + 1]),
                    nn.SiLU(inplace=True),
                ]
            )
        self.net = nn.Sequential(*layers)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """Extract [B, T_ssl, out_dim] from [B, samples] waveform."""
        if waveform.dim() == 2:
            waveform = waveform.unsqueeze(1)
        feats = self.net(waveform)
        return feats.transpose(1, 2)
