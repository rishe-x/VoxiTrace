"""Metric learning losses: AM-Softmax and Supervised Contrastive Loss."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class AMSoftmaxLoss(nn.Module):
    """Additive Margin Softmax Loss (CosFace) for compact hypersphere clustering.

    Why apply margin only during training: subtracting m from cos(theta_y)
    during training forces the model to pack bonafide embeddings tightly on the
    unit hypersphere so unseen vocoders fall outside. At inference, we use
    unshifted scale * cos(theta) for calibrated probabilities.
    """

    def __init__(self, scale: float = 30.0, margin: float = 0.35) -> None:
        super().__init__()
        self.scale = scale
        self.margin = margin

    def forward(self, cos_theta: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        one_hot = F.one_hot(labels, num_classes=cos_theta.size(-1)).float()
        if self.training:
            logits = self.scale * (cos_theta - one_hot * self.margin)
        else:
            logits = self.scale * cos_theta
        return F.cross_entropy(logits, labels)


class SupConLoss(nn.Module):
    """Supervised Contrastive Loss pulling same-class embeddings together."""

    def __init__(self, temperature: float = 0.07) -> None:
        super().__init__()
        self.temperature = temperature

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        embeddings = F.normalize(embeddings, p=2, dim=-1)
        bsz = embeddings.size(0)
        if bsz < 2:
            return embeddings.sum() * 0.0

        sim = torch.matmul(embeddings, embeddings.T) / self.temperature
        mask_self = torch.eye(bsz, dtype=torch.bool, device=embeddings.device)
        labels_eq = labels.unsqueeze(0) == labels.unsqueeze(1)
        pos_mask = labels_eq & ~mask_self

        # Safe guard: if a tiny batch has no positive pairs, return differentiable 0.
        if not pos_mask.any():
            return embeddings.sum() * 0.0

        # Numerical stability: subtract row max excluding self.
        sim_masked = sim.masked_fill(mask_self, float("-inf"))
        row_max = sim_masked.max(dim=1, keepdim=True).values.detach()
        logits = sim - row_max

        exp_logits = torch.exp(logits) * (~mask_self).float()
        log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True) + 1e-12)

        pos_per_row = pos_mask.sum(dim=1)
        valid = pos_per_row > 0
        mean_log_prob_pos = (pos_mask.float() * log_prob).sum(dim=1)[valid] / pos_per_row[valid]
        return -mean_log_prob_pos.mean()
