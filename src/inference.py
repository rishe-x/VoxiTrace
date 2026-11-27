"""End-to-end inference with chunk max-pooling, calibrated log-odds, and forensics."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Union

import numpy as np
import torch

from src.audio.preprocess import AudioPreprocessor
from src.forensics.gradcam import AudioExplainabilityEngine
from src.forensics.spectral_rules import ForensicSpectralInspector
from src.models.sonexa import SonexaModel


class DeepfakePredictor:
    """Runs chunked inference, calibrated log-odds scoring, and Grad-CAM forensics."""

    def __init__(
        self,
        model: SonexaModel,
        threshold: float = 0.5,
        device: str = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.threshold = float(np.clip(threshold, 1e-4, 1.0 - 1e-4))
        self.preprocessor = AudioPreprocessor()
        self.explainer = AudioExplainabilityEngine(self.model)
        self.inspector = ForensicSpectralInspector()

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        device: str = "cpu",
    ) -> "DeepfakePredictor":
        """Load a saved SonexaModel checkpoint for inference."""
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
        model = SonexaModel(
            backend=ckpt.get("backend", "aasist"),
            frontend=ckpt.get("frontend", "lightweight"),
        )
        model.load_state_dict(ckpt["model_state_dict"])
        threshold = ckpt.get("metrics", {}).get("threshold", 0.5)
        return cls(model=model, threshold=threshold, device=device)

    def _calibrated_log_odds(self, prob: float) -> float:
        """Convert spoof probability to threshold-centered log-odds score."""
        p = float(np.clip(prob, 1e-6, 1.0 - 1e-6))
        t = self.threshold
        return math.log(p / (1.0 - p)) - math.log(t / (1.0 - t))

    def predict(self, source: Union[str, Path, bytes, np.ndarray]) -> dict:
        """Analyze audio and return verdict, calibrated score, spectral rules, and Grad-CAM."""
        chunks = self.preprocessor.process(source).to(self.device)  # [N, 64000]

        with torch.no_grad():
            out = self.model(chunks)
            chunk_probs = torch.softmax(out["logits"], dim=-1)[:, 1].cpu().numpy()

        # Why chunk max-pooling instead of mean-pooling: mean-pooling dilutes
        # short spliced deepfake words inside long authentic recordings.
        best_idx = int(np.argmax(chunk_probs))
        spoof_prob = float(chunk_probs[best_idx])
        log_odds = self._calibrated_log_odds(spoof_prob)
        verdict = "SPOOF" if spoof_prob >= self.threshold else "BONAFIDE"

        best_chunk = chunks[best_idx : best_idx + 1]
        mel_spec, heatmap = self.explainer.generate_cam(best_chunk, target_class=1)
        fig = self.explainer.render_overlay(mel_spec, heatmap)
        spectral = self.inspector.inspect(best_chunk.squeeze(0).cpu().numpy())

        return {
            "verdict": verdict,
            "spoof_probability": spoof_prob,
            "log_odds": log_odds,
            "chunk_probabilities": chunk_probs.tolist(),
            "spectral_forensics": spectral,
            "gradcam_figure": fig,
        }
