"""Training loop with differential LRs, AMP, gradient clipping, and EER early stopping."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from src.training.losses import AMSoftmaxLoss, SupConLoss
from src.training.metrics import calculate_eer, calculate_min_tdcf, calculate_partial_auc


class SonexaTrainer:
    """Manages training, validation, and EER-based checkpointing for SonexaModel."""

    def __init__(
        self,
        model: torch.nn.Module,
        lr_backbone: float = 1e-4,
        lr_frontend: float = 1e-6,
        weight_decay: float = 1e-4,
        grad_clip: float = 1.0,
        scale: float = 30.0,
        margin: float = 0.35,
        supcon_weight: float = 0.1,
        supcon_temperature: float = 0.07,
        epochs: int = 20,
        patience: int = 5,
        device: str = "cpu",
        checkpoint_path: str | Path = "checkpoints/best_model.pt",
    ) -> None:
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.grad_clip = grad_clip
        self.supcon_weight = supcon_weight
        self.epochs = epochs
        self.patience = patience
        self.checkpoint_path = Path(checkpoint_path)

        self.am_loss = AMSoftmaxLoss(scale=scale, margin=margin).to(self.device)
        self.supcon_loss = SupConLoss(temperature=supcon_temperature).to(self.device)

        param_groups = []
        if getattr(self.model, "frontend", None) is not None:
            frontend_params = [p for p in self.model.frontend.parameters() if p.requires_grad]
            if frontend_params:
                param_groups.append({"params": frontend_params, "lr": lr_frontend})

        other_params = [
            p
            for name, p in self.model.named_parameters()
            if p.requires_grad and not name.startswith("frontend.")
        ]
        param_groups.append({"params": other_params, "lr": lr_backbone})

        self.optimizer = AdamW(param_groups, weight_decay=weight_decay)
        self.scheduler = CosineAnnealingLR(self.optimizer, T_max=max(1, epochs))
        self.use_amp = self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

    def train_epoch(self, loader: DataLoader) -> float:
        """Run one training epoch and return mean loss."""
        self.model.train()
        self.am_loss.train()
        total_loss = 0.0

        for waveforms, labels in loader:
            waveforms = waveforms.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp):
                out = self.model(waveforms)
                loss_am = self.am_loss(out["cos_theta"], labels)
                loss_sc = self.supcon_loss(out["embedding"], labels)
                loss = loss_am + self.supcon_weight * loss_sc

            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()

            total_loss += float(loss.item())

        self.scheduler.step()
        return total_loss / max(1, len(loader))

    @torch.no_grad()
    def evaluate(self, loader: DataLoader) -> dict[str, float]:
        """Evaluate on validation/eval set and compute EER, min-tDCF, and pAUC."""
        self.model.eval()
        all_scores, all_labels = [], []

        for waveforms, labels in loader:
            waveforms = waveforms.to(self.device)
            out = self.model(waveforms)
            probs = torch.softmax(out["logits"], dim=-1)[:, 1]
            all_scores.append(probs.cpu().numpy())
            all_labels.append(labels.numpy())

        scores = np.concatenate(all_scores, axis=0)
        labels_np = np.concatenate(all_labels, axis=0)
        eer, threshold = calculate_eer(scores, labels_np)
        min_tdcf = calculate_min_tdcf(scores, labels_np)
        pauc = calculate_partial_auc(scores, labels_np, max_fpr=0.05)
        return {
            "eer": eer,
            "threshold": threshold,
            "min_tdcf": min_tdcf,
            "partial_auc": pauc,
        }

    def fit(self, train_loader: DataLoader, val_loader: DataLoader) -> dict[str, float]:
        """Train with early stopping on lowest validation EER."""
        best_eer = float("inf")
        best_metrics: dict[str, float] = {}
        stale_epochs = 0

        for epoch in range(1, self.epochs + 1):
            train_loss = self.train_epoch(train_loader)
            metrics = self.evaluate(val_loader)
            print(
                f"Epoch {epoch}/{self.epochs} | loss={train_loss:.4f} | "
                f"val_EER={metrics['eer']:.2f}% | min-tDCF={metrics['min_tdcf']:.4f} | "
                f"pAUC={metrics['partial_auc']:.4f}"
            )

            if metrics["eer"] < best_eer:
                best_eer = metrics["eer"]
                best_metrics = metrics
                stale_epochs = 0
                self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "model_state_dict": self.model.state_dict(),
                        "backend": self.model.backend_name,
                        "frontend": self.model.frontend_name,
                        "metrics": metrics,
                    },
                    self.checkpoint_path,
                )
            else:
                stale_epochs += 1
                if stale_epochs >= self.patience:
                    print(f"Early stopping triggered at epoch {epoch}.")
                    break

        return best_metrics
