"""Audio decoding, polyphase resampling, energy VAD, and 4.0s chunking."""

from __future__ import annotations

import io
from math import gcd
from pathlib import Path
from typing import Union

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly


class AudioPreprocessor:
    """Converts raw audio into normalized 16 kHz 4.0s chunks for model inference."""

    def __init__(
        self,
        sample_rate: int = 16000,
        chunk_samples: int = 64000,
        hop_samples: int = 32000,
        min_signal_peak: float = 1e-4,
        energy_floor: float = 1e-4,
        frame_duration_ms: int = 20,
        frame_hop_ms: int = 10,
        silence_margin_ms: int = 100,
        normalization_peak: float = 0.99,
        vad_mode: str = "energy",
    ) -> None:
        self.sample_rate = sample_rate
        self.chunk_samples = chunk_samples
        self.hop_samples = hop_samples
        self.min_signal_peak = min_signal_peak
        self.energy_floor = energy_floor
        self.frame_duration_ms = frame_duration_ms
        self.frame_hop_ms = frame_hop_ms
        self.silence_margin_ms = silence_margin_ms
        self.normalization_peak = normalization_peak
        self.vad_mode = vad_mode

    def load_audio(self, source: Union[str, Path, bytes, np.ndarray]) -> tuple[np.ndarray, int]:
        """Decode file path, raw bytes, or array into mono float32 waveform."""
        if isinstance(source, np.ndarray):
            wav = source.astype(np.float32)
            sr = self.sample_rate
        elif isinstance(source, (bytes, bytearray)):
            wav, sr = sf.read(io.BytesIO(source), dtype="float32", always_2d=False)
        else:
            wav, sr = sf.read(str(source), dtype="float32", always_2d=False)

        if wav.ndim > 1:
            wav = np.mean(wav, axis=-1)
        return np.asarray(wav, dtype=np.float32), int(sr)

    def resample(self, waveform: np.ndarray, orig_sr: int) -> np.ndarray:
        """Resample to target sample_rate using polyphase FIR filtering.

        Why resample_poly: it applies a Kaiser-windowed low-pass anti-aliasing filter
        before decimation/interpolation, preventing high-frequency aliasing that
        could mimic or mask neural vocoder artifacts.
        """
        if orig_sr == self.sample_rate or len(waveform) == 0:
            return waveform
        divisor = gcd(orig_sr, self.sample_rate)
        up = self.sample_rate // divisor
        down = orig_sr // divisor
        return resample_poly(waveform, up, down).astype(np.float32)

    def trim_silence(self, waveform: np.ndarray) -> np.ndarray:
        """Trim only leading/trailing silence while keeping internal pauses intact.

        Why keep internal pauses and a 100 ms margin: neural deepfakes often splice
        synthesized words into real speech, leaving micro-artifacts at word boundaries.
        """
        if self.vad_mode != "energy" or len(waveform) == 0:
            return waveform

        frame_len = max(1, int(self.sample_rate * self.frame_duration_ms / 1000))
        hop_len = max(1, int(self.sample_rate * self.frame_hop_ms / 1000))
        if len(waveform) < frame_len:
            return waveform

        n_frames = 1 + (len(waveform) - frame_len) // hop_len
        rms = np.array(
            [
                np.sqrt(np.mean(waveform[i * hop_len : i * hop_len + frame_len] ** 2) + 1e-12)
                for i in range(n_frames)
            ]
        )
        active = np.where(rms > self.energy_floor)[0]
        if len(active) == 0:
            return waveform

        margin = int(self.sample_rate * self.silence_margin_ms / 1000)
        start = max(0, int(active[0]) * hop_len - margin)
        end = min(len(waveform), int(active[-1]) * hop_len + frame_len + margin)
        return waveform[start:end]

    def normalize(self, waveform: np.ndarray) -> np.ndarray:
        """Peak-normalize non-silent audio to normalization_peak."""
        peak = float(np.max(np.abs(waveform))) if len(waveform) > 0 else 0.0
        if peak < self.min_signal_peak:
            return waveform
        return (waveform * (self.normalization_peak / peak)).astype(np.float32)

    def chunk(self, waveform: np.ndarray) -> torch.Tensor:
        """Slice waveform into overlapping 4.0s chunks -> [Num_Chunks, chunk_samples]."""
        if len(waveform) == 0:
            return torch.zeros((1, self.chunk_samples), dtype=torch.float32)

        if len(waveform) <= self.chunk_samples:
            padded = np.zeros(self.chunk_samples, dtype=np.float32)
            padded[: len(waveform)] = waveform
            return torch.from_numpy(padded).unsqueeze(0)

        chunks = []
        for start in range(0, len(waveform) - self.chunk_samples + 1, self.hop_samples):
            chunks.append(waveform[start : start + self.chunk_samples])

        # Include trailing tail if the last hop didn't cover the end of the utterance.
        last_start = (len(chunks) - 1) * self.hop_samples
        if last_start + self.chunk_samples < len(waveform):
            tail = waveform[-self.chunk_samples :]
            chunks.append(tail)

        return torch.from_numpy(np.stack(chunks, axis=0)).float()

    def process(self, source: Union[str, Path, bytes, np.ndarray]) -> torch.Tensor:
        """Full preprocessing pipeline: decode -> resample -> VAD -> normalize -> chunk."""
        wav, orig_sr = self.load_audio(source)
        wav = self.resample(wav, orig_sr)

        # Check raw peak before VAD/normalization so pure-silence hiss is never amplified.
        raw_peak = float(np.max(np.abs(wav))) if len(wav) > 0 else 0.0
        if raw_peak < self.min_signal_peak:
            return torch.zeros((1, self.chunk_samples), dtype=torch.float32)

        # Run VAD before peak normalization so quiet background noise isn't boosted first.
        wav = self.trim_silence(wav)
        wav = self.normalize(wav)
        return self.chunk(wav)
