"""CLI entry point for training VoxiTrace models (supports --smoke-test on CPU)."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import yaml
from torch.utils.data import DataLoader

from scripts.prepare_manifests import assert_speaker_disjoint
from src.data.dataset import ASVSpoofDataset, BalancedClassSampler
from src.models.sonexa import SonexaModel
from src.training.trainer import SonexaTrainer


def _make_synthetic_records(prefix: str, speakers: list[str], n_per_class: int = 4) -> list[dict]:
    """Generate speaker-disjoint synthetic 4.0s waveforms for CPU smoke testing."""
    rng = np.random.default_rng(0 if prefix == "train" else 1)
    t = np.linspace(0.0, 4.0, 64000, endpoint=False, dtype=np.float32)
    records: list[dict] = []
    for i in range(n_per_class * 2):
        label = i % 2  # 0 = bonafide, 1 = spoof
        spk = speakers[i % len(speakers)]
        freq = 220.0 if label == 0 else 440.0
        wav = 0.5 * np.sin(2.0 * np.pi * freq * t) + 0.05 * rng.normal(size=t.shape).astype(np.float32)
        records.append(
            {
                "utt_id": f"{prefix}_{i}",
                "speaker_id": spk,
                "waveform": wav,
                "sample_rate": 16000,
                "label": label,
            }
        )
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Train VoxiTrace deepfake detector.")
    parser.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    parser.add_argument("--backend", type=str, default=None, choices=["aasist", "lightcnn"])
    parser.add_argument("--train-manifest", type=Path, default=None)
    parser.add_argument("--val-manifest", type=Path, default=None)
    parser.add_argument("--smoke-test", action="store_true", help="Run 1-epoch synthetic CPU check.")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    backend = args.backend or cfg["model"]["backend"]
    frontend = cfg["model"]["frontend"]
    train_cfg = cfg["training"]
    epochs = 1 if args.smoke_test else train_cfg["epochs"]
    batch_size = 4 if args.smoke_test else train_cfg["batch_size"]

    if args.smoke_test:
        train_source = _make_synthetic_records("train", ["spk_t1", "spk_t2"])
        val_source = _make_synthetic_records("val", ["spk_v1", "spk_v2"])
        assert_speaker_disjoint(train_source, val_source)
    else:
        if not args.train_manifest or not args.val_manifest:
            raise ValueError("--train-manifest and --val-manifest are required unless --smoke-test is set.")
        train_source = args.train_manifest
        val_source = args.val_manifest

    train_ds = ASVSpoofDataset(train_source, is_train=True)
    val_ds = ASVSpoofDataset(val_source, is_train=False)

    train_labels = [int(r["label"]) for r in train_ds.records]
    sampler = BalancedClassSampler(train_labels)
    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = SonexaModel(
        backend=backend,
        frontend=frontend,
        embedding_dim=cfg["model"]["embedding_dim"],
        num_classes=cfg["model"]["num_classes"],
        scale=cfg["model"]["scale"],
    )
    trainer = SonexaTrainer(
        model=model,
        lr_backbone=train_cfg["lr_backbone"],
        lr_frontend=train_cfg["lr_frontend"],
        weight_decay=train_cfg["weight_decay"],
        grad_clip=train_cfg["grad_clip"],
        scale=cfg["model"]["scale"],
        margin=cfg["model"]["margin"],
        supcon_weight=train_cfg["supcon_weight"],
        supcon_temperature=train_cfg["supcon_temperature"],
        epochs=epochs,
        patience=train_cfg["early_stopping_patience"],
        device=cfg["inference"]["device"],
    )
    best = trainer.fit(train_loader, val_loader)
    print(f"Training complete. Best validation metrics: {best}")


if __name__ == "__main__":
    main()
