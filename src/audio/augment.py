"""Anti-overfitting audio augmentations: RawBoost (Series 1-4) and CodecSimulator."""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, lfilter, sosfilt


class RawBoost:
    """Waveform-level data augmentation for anti-spoofing generalization.

    Simulates acoustic channel multipath, non-linear hardware clipping, and
    1/f^alpha colored noise so models don't overfit to clean studio recordings.
    """

    def __init__(self, sample_rate: int = 16000, seed: int | None = None) -> None:
        self.sample_rate = sample_rate
        self.rng = np.random.default_rng(seed)

    def series1_convolutive(self, wav: np.ndarray, n_taps: int = 64) -> np.ndarray:
        """Series 1: linear convolutive multipath / room impulse distortion."""
        ir = self.rng.normal(0.0, 1.0, size=n_taps).astype(np.float32)
        decay = np.exp(-np.linspace(0.0, 4.0, n_taps, dtype=np.float32))
        ir = ir * decay
        ir[0] = 1.0
        ir /= np.sqrt(np.sum(ir ** 2) + 1e-8)
        return lfilter(ir, [1.0], wav).astype(np.float32)

    def series2_clipping(self, wav: np.ndarray) -> np.ndarray:
        """Series 2: non-linear soft-saturation / ADC clipping distortion."""
        drive = float(self.rng.uniform(1.2, 3.0))
        saturated = np.tanh(wav * drive) / np.tanh(drive)
        return saturated.astype(np.float32)

    def series3_colored_noise(self, wav: np.ndarray) -> np.ndarray:
        """Series 3: additive 1/f^alpha colored noise at 10–40 dB SNR."""
        white = self.rng.normal(0.0, 1.0, size=len(wav))
        spectrum = np.fft.rfft(white)
        freqs = np.fft.rfftfreq(len(wav), d=1.0 / self.sample_rate)
        alpha = float(self.rng.uniform(0.5, 1.5))
        scale = 1.0 / np.maximum(freqs, 1.0) ** (alpha / 2.0)
        noise = np.fft.irfft(spectrum * scale, n=len(wav)).astype(np.float32)

        sig_power = float(np.mean(wav ** 2)) + 1e-12
        noise_power = float(np.mean(noise ** 2)) + 1e-12
        snr_db = float(self.rng.uniform(10.0, 40.0))
        target_noise_power = sig_power / (10.0 ** (snr_db / 10.0))
        noise *= np.sqrt(target_noise_power / noise_power)
        return (wav + noise).astype(np.float32)

    def __call__(self, wav: np.ndarray, mode: int | None = None) -> np.ndarray:
        """Apply RawBoost Series 1, 2, 3, or 4 (stochastic combination)."""
        if mode is None:
            mode = int(self.rng.integers(1, 5))
        if mode == 1:
            return self.series1_convolutive(wav)
        if mode == 2:
            return self.series2_clipping(wav)
        if mode == 3:
            return self.series3_colored_noise(wav)
        # Series 4: stochastic chain of all three distortions
        out = self.series1_convolutive(wav)
        out = self.series2_clipping(out)
        return self.series3_colored_noise(out)


class CodecSimulator:
    """Simulates telephony bandpass (300–3400 Hz) and mu-law companding."""

    def __init__(self, sample_rate: int = 16000, mu: int = 255, seed: int | None = None) -> None:
        self.sample_rate = sample_rate
        self.mu = mu
        self.rng = np.random.default_rng(seed)

    def _mu_law_compand(self, wav: np.ndarray) -> np.ndarray:
        """8-bit mu-law compression and expansion."""
        x = np.clip(wav, -1.0, 1.0)
        encoded = np.sign(x) * np.log1p(self.mu * np.abs(x)) / np.log1p(self.mu)
        quantized = np.round(encoded * 127.0) / 127.0
        decoded = np.sign(quantized) * ((1.0 + self.mu) ** np.abs(quantized) - 1.0) / self.mu
        return decoded.astype(np.float32)

    def __call__(self, wav: np.ndarray, low_hz: float = 300.0, high_hz: float | None = None) -> np.ndarray:
        """Apply bandpass filtering followed by mu-law companding."""
        if high_hz is None:
            high_hz = float(self.rng.choice([3400.0, 4000.0, 6500.0]))
        nyq = 0.5 * self.sample_rate
        sos = butter(4, [low_hz / nyq, min(high_hz / nyq, 0.99)], btype="bandpass", output="sos")
        filtered = sosfilt(sos, wav).astype(np.float32)
        return self._mu_law_compand(filtered)
