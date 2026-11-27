"""DSP forensic rules: Welch HF drop, checkerboard ripples, and phase incoherence."""

from __future__ import annotations

import numpy as np
from scipy.signal import stft, welch


class ForensicSpectralInspector:
    """Computes interpretable signal-level indicators of neural vocoder synthesis."""

    def __init__(self, sample_rate: int = 16000) -> None:
        self.sample_rate = sample_rate

    def welch_hf_energy_drop(self, wav: np.ndarray) -> float:
        """Mean PSD drop (dB) between <4.0 kHz speech band and >4.2 kHz upper band."""
        freqs, psd = welch(wav, fs=self.sample_rate, nperseg=min(512, len(wav)))
        psd_db = 10.0 * np.log10(np.maximum(psd, 1e-12))
        low_mask = (freqs >= 300.0) & (freqs <= 4000.0)
        high_mask = freqs > 4200.0
        low_db = float(np.mean(psd_db[low_mask])) if np.any(low_mask) else 0.0
        high_db = float(np.mean(psd_db[high_mask])) if np.any(high_mask) else low_db
        return low_db - high_db

    def hf_autocorrelation_ripples(self, wav: np.ndarray) -> float:
        """Detect periodic transposed-conv checkerboard ripples above 4.0 kHz."""
        freqs, _, zxx = stft(wav, fs=self.sample_rate, nperseg=512, noverlap=352)
        hf_mag = np.abs(zxx[freqs > 4000.0, :])
        if hf_mag.size == 0:
            return 0.0
        spec_profile = np.mean(hf_mag, axis=1)
        spec_centered = spec_profile - np.mean(spec_profile)
        norm = np.sum(spec_centered ** 2) + 1e-12
        acf = np.correlate(spec_centered, spec_centered, mode="full")[len(spec_centered) - 1 :] / norm
        return float(np.max(np.abs(acf[1:6]))) if len(acf) > 6 else 0.0

    def phase_incoherence(self, wav: np.ndarray) -> float:
        """Measure STFT second-order phase difference across time frames."""
        _, _, zxx = stft(wav, fs=self.sample_rate, nperseg=512, noverlap=352)
        if zxx.shape[1] < 3:
            return 0.0
        unwrapped = np.unwrap(np.angle(zxx), axis=1)
        phase_d2 = np.diff(unwrapped, n=2, axis=1)
        return float(np.mean(np.abs(phase_d2)))

    def inspect(self, wav: np.ndarray) -> dict[str, float | list[str]]:
        """Run all spectral forensic checks and summarize notable anomalies."""
        hf_drop_db = self.welch_hf_energy_drop(wav)
        ripple_score = self.hf_autocorrelation_ripples(wav)
        phase_score = self.phase_incoherence(wav)

        flags: list[str] = []
        if hf_drop_db > 25.0:
            flags.append(f"Sharp >4.2 kHz energy roll-off ({hf_drop_db:.1f} dB drop)")
        if ripple_score > 0.35:
            flags.append(f"High-frequency upsampling ripple (acf={ripple_score:.2f})")
        if phase_score > 1.2:
            flags.append(f"Elevated STFT phase incoherence ({phase_score:.2f} rad)")

        return {
            "hf_drop_db": hf_drop_db,
            "hf_ripple_acf": ripple_score,
            "phase_incoherence": phase_score,
            "flags": flags,
        }
