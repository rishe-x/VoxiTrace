"""PyTorch Dataset and 50/50 class-balanced sampler for ASVspoof manifests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from torch.utils.data import Dataset, WeightedRandomSampler

from src.audio.preprocess import AudioPreprocessor


class ASVSpoofDataset(Dataset):
    """Loads 4.0s audio crops from a JSONL manifest or in-memory record list.

    Label convention: 0 = bonafide, 1 = spoof.
    """

    def __init__(
        self,
        manifest_or_records: str | Path | list[dict],
        sample_rate: int = 16000,
        chunk_samples: int = 64000,
        is_train: bool = True,
        augment_fn: Callable[[np.ndarray], np.ndarray] | None = None,
        seed: int = 42,
    ) -> None:
        if isinstance(manifest_or_records, (str, Path)):
            with open(manifest_or_records, "r", encoding="utf-8") as f:
                self.records = [json.loads(line) for line in f if line.strip()]
        else:
            self.records = list(manifest_or_records)

        self.chunk_samples = chunk_samples
        self.is_train = is_train
        self.augment_fn = augment_fn
        self.rng = np.random.default_rng(seed)
        self.preprocessor = AudioPreprocessor(
            sample_rate=sample_rate,
            chunk_samples=chunk_samples,
        )

    def __len__(self) -> int:
        return len(self.records)

    def _crop_or_pad(self, wav: np.ndarray) -> np.ndarray:
        """Random 4.0s crop in training; deterministic center crop in eval."""
        n = len(wav)
        if n == self.chunk_samples:
            return wav
        if n < self.chunk_samples:
            padded = np.zeros(self.chunk_samples, dtype=np.float32)
            padded[:n] = wav
            return padded
        if self.is_train:
            start = int(self.rng.integers(0, n - self.chunk_samples + 1))
        else:
            start = (n - self.chunk_samples) // 2
        return wav[start : start + self.chunk_samples]

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        rec = self.records[idx]
        if "waveform" in rec:
            wav = np.asarray(rec["waveform"], dtype=np.float32)
            sr = int(rec.get("sample_rate", self.preprocessor.sample_rate))
        else:
            wav, sr = self.preprocessor.load_audio(rec["audio_path"])

        wav = self.preprocessor.resample(wav, sr)
        raw_peak = float(np.max(np.abs(wav))) if len(wav) > 0 else 0.0
        if raw_peak >= self.preprocessor.min_signal_peak:
            wav = self.preprocessor.trim_silence(wav)
            wav = self.preprocessor.normalize(wav)

        wav = self._crop_or_pad(wav)
        if self.is_train and self.augment_fn is not None:
            wav = self.augment_fn(wav)

        label = int(rec["label"])
        return torch.from_numpy(wav).float(), torch.tensor(label, dtype=torch.long)


class BalancedClassSampler(WeightedRandomSampler):
    """Samples 50% bonafide (0) and 50% spoof (1) to counter ASVspoof's ~9:1 skew."""

    def __init__(self, labels: list[int], num_samples: int | None = None) -> None:
        counts = np.bincount(np.asarray(labels, dtype=np.int64), minlength=2)
        class_weights = 1.0 / np.maximum(counts, 1)
        sample_weights = [float(class_weights[y]) for y in labels]
        super().__init__(
            weights=torch.DoubleTensor(sample_weights),
            num_samples=num_samples or len(labels),
            replacement=True,
        )
