"""AASIST: Spectral & Temporal Graph Attention Network for spoofing detection."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class GraphAttentionLayer(nn.Module):
    """Single-head scaled Graph Attention Layer (GAT) over node embeddings [B, N, D]."""

    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.proj = nn.Linear(in_dim, out_dim, bias=False)
        self.attn_l = nn.Linear(out_dim, 1, bias=False)
        self.attn_r = nn.Linear(out_dim, 1, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute attention-weighted node updates -> [B, N, out_dim]."""
        h = self.proj(x)
        e_l = self.attn_l(h)                  # [B, N, 1]
        e_r = self.attn_r(h).transpose(1, 2)  # [B, 1, N]
        scores = F.leaky_relu(e_l + e_r, negative_slope=0.2)
        attn = self.dropout(F.softmax(scores, dim=-1))
        out = torch.bmm(attn, h)
        if x.size(-1) == out.size(-1):
            out = out + x
        return self.norm(F.elu(out))


class AASISTBackbone(nn.Module):
    """Spectral + Temporal Graph Attention backbone outputting 128-d L2 embeddings."""

    def __init__(
        self,
        in_dim: int = 256,
        enc_channels: int = 64,
        graph_dim: int = 64,
        embedding_dim: int = 128,
    ) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=(5, 3), stride=(2, 1), padding=(2, 1), bias=False),
            nn.BatchNorm2d(32),
            nn.SELU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 2), stride=(2, 2)),
            nn.Conv2d(32, enc_channels, kernel_size=(3, 3), stride=(2, 1), padding=(1, 1), bias=False),
            nn.BatchNorm2d(enc_channels),
            nn.SELU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 2), stride=(2, 2)),
        )
        self.node_proj = nn.Linear(enc_channels, graph_dim)
        self.spec_gat = GraphAttentionLayer(graph_dim, graph_dim)
        self.temp_gat = GraphAttentionLayer(graph_dim, graph_dim)
        self.hetero_gat = GraphAttentionLayer(graph_dim, graph_dim)
        self.out_proj = nn.Linear(graph_dim * 2, embedding_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode [B, T_ssl, D] frontend features into [B, embedding_dim] L2 embeddings."""
        # Treat feature dimension D as spectral axis: [B, 1, D, T_ssl]
        z = x.transpose(1, 2).unsqueeze(1)
        z = self.encoder(z)  # [B, C, F_sub, T_sub]

        # Spectral nodes: pool across time; Temporal nodes: pool across frequency.
        spec_nodes = self.node_proj(z.mean(dim=-1).transpose(1, 2))  # [B, F_sub, D_g]
        temp_nodes = self.node_proj(z.mean(dim=-2).transpose(1, 2))  # [B, T_sub, D_g]

        spec_nodes = self.spec_gat(spec_nodes)
        temp_nodes = self.temp_gat(temp_nodes)

        # Heterogeneous fusion lets spectral artifacts attend to temporal frames.
        hetero = torch.cat([spec_nodes, temp_nodes], dim=1)
        hetero = self.hetero_gat(hetero)

        pooled = torch.cat([hetero.max(dim=1).values, hetero.mean(dim=1)], dim=-1)
        return F.normalize(self.out_proj(pooled), p=2, dim=-1)
