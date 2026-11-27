"""Layer Grad-CAM explainability aligned to 128-bin Log Mel-Spectrograms."""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.audio.features import MelSpectrogramExtractor


class AudioExplainabilityEngine:
    """Computes Grad-CAM heatmaps over a target conv layer and aligns to Mel bins."""

    def __init__(self, model: nn.Module, target_layer: nn.Module | None = None) -> None:
        self.model = model
        self.target_layer = target_layer or self._infer_target_layer(model)
        self.mel_extractor = MelSpectrogramExtractor()

    @staticmethod
    def _infer_target_layer(model: nn.Module) -> nn.Module:
        """Select the final spatial/convolutional feature map layer."""
        if getattr(model, "backend_name", None) == "lightcnn":
            return model.backbone.stage3
        if getattr(model, "backend_name", None) == "aasist":
            return model.backbone.encoder
        raise ValueError("Cannot infer target_layer; please pass target_layer explicitly.")

    def generate_cam(self, waveform: torch.Tensor, target_class: int = 1) -> tuple[np.ndarray, np.ndarray]:
        """Return (mel_spec [128, T], gradcam_heatmap [128, T]) for a single waveform."""
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)

        activations: list[torch.Tensor] = []
        gradients: list[torch.Tensor] = []

        def fwd_hook(_mod: nn.Module, _inp: tuple, out: torch.Tensor) -> None:
            activations.append(out)

        def bwd_hook(_mod: nn.Module, _grad_in: tuple, grad_out: tuple[torch.Tensor, ...]) -> None:
            gradients.append(grad_out[0])

        was_training = self.model.training
        self.model.eval()
        fwd_handle = self.target_layer.register_forward_hook(fwd_hook)
        bwd_handle = self.target_layer.register_full_backward_hook(bwd_hook)

        try:
            self.model.zero_grad(set_to_none=True)
            out = self.model(waveform)
            score = out["logits"][:, target_class].sum()
            score.backward()

            act = activations[0]   # [1, C, H, W]
            grad = gradients[0]    # [1, C, H, W]
            weights = grad.mean(dim=(-2, -1), keepdim=True)
            cam = F.relu((weights * act).sum(dim=1, keepdim=True))

            with torch.no_grad():
                mel = self.mel_extractor(waveform).squeeze(0)  # [128, T]
                cam_resized = F.interpolate(
                    cam,
                    size=mel.shape,
                    mode="bilinear",
                    align_corners=False,
                ).squeeze(0).squeeze(0)
                cam_np = cam_resized.cpu().numpy()
                cam_np = (cam_np - cam_np.min()) / (cam_np.max() - cam_np.min() + 1e-8)
                return mel.cpu().numpy(), cam_np
        finally:
            fwd_handle.remove()
            bwd_handle.remove()
            self.model.train(was_training)

    @staticmethod
    def render_overlay(mel_spec: np.ndarray, heatmap: np.ndarray) -> plt.Figure:
        """Render Log Mel-Spectrogram with semi-transparent Grad-CAM overlay."""
        fig, ax = plt.subplots(figsize=(8, 3.5), dpi=120)
        ax.imshow(mel_spec, origin="lower", aspect="auto", cmap="magma")
        ax.imshow(heatmap, origin="lower", aspect="auto", cmap="jet", alpha=0.45)
        ax.set_title("VoxiTrace Forensic Grad-CAM Overlay (128-bin Log Mel)")
        ax.set_xlabel("Time Frames (10 ms hop)")
        ax.set_ylabel("Mel Frequency Bins")
        fig.tight_layout()
        return fig
