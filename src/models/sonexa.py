"""Unified SonexaModel combining frontend/features, backbone, and AM-Softmax head."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.audio.features import LFCCExtractor
from src.models.aasist import AASISTBackbone
from src.models.frontend import LightweightWaveformFrontEnd, WavLMFrontEnd
from src.models.lightcnn import LightCNN29


class AMSoftmaxClassifierHead(nn.Module):
    """Cosine-similarity classifier head on the unit hypersphere."""

    def __init__(self, embedding_dim: int = 128, num_classes: int = 2, scale: float = 30.0) -> None:
        super().__init__()
        self.scale = scale
        self.weight = nn.Parameter(torch.randn(num_classes, embedding_dim))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, embedding: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (cos_theta, scaled_logits) for training loss and inference."""
        norm_emb = F.normalize(embedding, p=2, dim=-1)
        norm_w = F.normalize(self.weight, p=2, dim=-1)
        cos_theta = F.linear(norm_emb, norm_w)
        return cos_theta, self.scale * cos_theta


class SonexaModel(nn.Module):
    """Unified deepfake detection model supporting LightCNN-29 and WavLM/CPU + AASIST."""

    def __init__(
        self,
        backend: str = "aasist",
        frontend: str = "lightweight",
        embedding_dim: int = 128,
        num_classes: int = 2,
        scale: float = 30.0,
    ) -> None:
        super().__init__()
        self.backend_name = backend
        self.frontend_name = frontend

        if backend == "lightcnn":
            self.feature_extractor = LFCCExtractor()
            self.frontend = None
            self.backbone = LightCNN29(in_channels=3, embedding_dim=embedding_dim)
        elif backend == "aasist":
            self.feature_extractor = None
            if frontend == "wavlm":
                self.frontend = WavLMFrontEnd()
            else:
                self.frontend = LightweightWaveformFrontEnd(out_dim=256)
            self.backbone = AASISTBackbone(
                in_dim=self.frontend.out_dim,
                embedding_dim=embedding_dim,
            )
        else:
            raise ValueError(f"Unsupported backend: {backend}")

        self.head = AMSoftmaxClassifierHead(
            embedding_dim=embedding_dim,
            num_classes=num_classes,
            scale=scale,
        )

    def forward(self, waveform: torch.Tensor) -> dict[str, torch.Tensor]:
        """Run forward pass on [B, samples] waveform."""
        if self.backend_name == "lightcnn":
            feats = self.feature_extractor(waveform)
            embedding = self.backbone(feats)
        else:
            feats = self.frontend(waveform)
            embedding = self.backbone(feats)

        cos_theta, logits = self.head(embedding)
        return {
            "logits": logits,
            "cos_theta": cos_theta,
            "embedding": embedding,
        }
