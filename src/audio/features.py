"""Acoustic feature extractors: LFCC (static + delta + delta-delta) and Mel-Spectrogram."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


def _build_linear_filterbank(n_fft: int, sample_rate: int, n_filters: int) -> torch.Tensor:
    """Build triangular filters spaced linearly from 0 to Nyquist (8 kHz)."""
    n_freqs = n_fft // 2 + 1
    freqs = torch.linspace(0.0, sample_rate / 2.0, n_freqs)
    edges = torch.linspace(0.0, sample_rate / 2.0, n_filters + 2)

    fb = torch.zeros((n_filters, n_freqs), dtype=torch.float32)
    for i in range(n_filters):
        left, center, right = edges[i], edges[i + 1], edges[i + 2]
        up = (freqs - left) / (center - left + 1e-12)
        down = (right - freqs) / (right - center + 1e-12)
        fb[i] = torch.clamp(torch.minimum(up, down), min=0.0)
    return fb


def _build_mel_filterbank(n_fft: int, sample_rate: int, n_mels: int) -> torch.Tensor:
    """Build triangular filters spaced on the perceptual Mel scale."""
    def hz_to_mel(hz: torch.Tensor) -> torch.Tensor:
        return 2595.0 * torch.log10(1.0 + hz / 700.0)

    def mel_to_hz(mel: torch.Tensor) -> torch.Tensor:
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    n_freqs = n_fft // 2 + 1
    freqs = torch.linspace(0.0, sample_rate / 2.0, n_freqs)
    mel_edges = torch.linspace(
        hz_to_mel(torch.tensor(0.0)),
        hz_to_mel(torch.tensor(sample_rate / 2.0)),
        n_mels + 2,
    )
    hz_edges = mel_to_hz(mel_edges)

    fb = torch.zeros((n_mels, n_freqs), dtype=torch.float32)
    for i in range(n_mels):
        left, center, right = hz_edges[i], hz_edges[i + 1], hz_edges[i + 2]
        up = (freqs - left) / (center - left + 1e-12)
        down = (right - freqs) / (right - center + 1e-12)
        fb[i] = torch.clamp(torch.minimum(up, down), min=0.0)
    return fb


def _dct_ii_matrix(n_filters: int, n_coeffs: int) -> torch.Tensor:
    """Orthonormal DCT-II matrix of shape [n_coeffs, n_filters]."""
    n = torch.arange(n_filters, dtype=torch.float32).unsqueeze(0)
    k = torch.arange(n_coeffs, dtype=torch.float32).unsqueeze(1)
    dct = torch.cos(math.pi * (n + 0.5) * k / n_filters)
    dct[0] *= math.sqrt(1.0 / n_filters)
    if n_coeffs > 1:
        dct[1:] *= math.sqrt(2.0 / n_filters)
    return dct


def _compute_delta(feat: torch.Tensor, win: int = 2) -> torch.Tensor:
    """Compute first-order temporal derivative over [B, C, T] with edge padding."""
    padded = torch.nn.functional.pad(feat, (win, win), mode="replicate")
    weights = torch.arange(-win, win + 1, dtype=feat.dtype, device=feat.device)
    denom = float(torch.sum(weights ** 2))
    delta = torch.zeros_like(feat)
    for idx, w in enumerate(weights):
        delta = delta + w * padded[:, :, idx : idx + feat.shape[-1]]
    return delta / denom


class LFCCExtractor(nn.Module):
    """Linear Frequency Cepstral Coefficients with static, delta, and delta-delta.

    Why LFCC instead of Mel: Mel-scale warps and compresses >4 kHz frequencies,
    whereas neural vocoders often leave aliasing, phase, and checkerboard
    artifacts in the 4–8 kHz band that linear filters preserve cleanly.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        n_fft: int = 512,
        win_length: int = 400,
        hop_length: int = 160,
        n_filters: int = 20,
        n_lfcc: int = 20,
    ) -> None:
        super().__init__()
        self.n_fft = n_fft
        self.win_length = win_length
        self.hop_length = hop_length
        self.register_buffer("window", torch.hann_window(win_length))
        self.register_buffer("fb", _build_linear_filterbank(n_fft, sample_rate, n_filters))
        self.register_buffer("dct", _dct_ii_matrix(n_filters, n_lfcc))

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """Extract [B, 3, n_lfcc, T] from waveform [B, samples]."""
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)
        stft = torch.stft(
            waveform,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window,
            return_complex=True,
        )
        power = stft.abs().pow(2)
        filter_energy = torch.matmul(self.fb, power)
        log_energy = torch.log(torch.clamp(filter_energy, min=1e-10))
        static = torch.matmul(self.dct, log_energy)
        delta = _compute_delta(static)
        delta2 = _compute_delta(delta)
        return torch.stack([static, delta, delta2], dim=1)


class MelSpectrogramExtractor(nn.Module):
    """128-bin Log Mel-Spectrogram for Grad-CAM forensic visualization."""

    def __init__(
        self,
        sample_rate: int = 16000,
        n_fft: int = 512,
        win_length: int = 400,
        hop_length: int = 160,
        n_mels: int = 128,
    ) -> None:
        super().__init__()
        self.n_fft = n_fft
        self.win_length = win_length
        self.hop_length = hop_length
        self.register_buffer("window", torch.hann_window(win_length))
        self.register_buffer("fb", _build_mel_filterbank(n_fft, sample_rate, n_mels))

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """Extract [B, n_mels, T] log-mel spectrogram from [B, samples]."""
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)
        stft = torch.stft(
            waveform,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window,
            return_complex=True,
        )
        power = stft.abs().pow(2)
        mel_energy = torch.matmul(self.fb, power)
        return torch.log(torch.clamp(mel_energy, min=1e-10))
