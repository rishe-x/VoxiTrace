"""Unit and integration tests for the VoxiTrace pipeline."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch

from scripts.prepare_manifests import assert_speaker_disjoint
from src.audio.augment import CodecSimulator, RawBoost
from src.audio.features import LFCCExtractor, MelSpectrogramExtractor
from src.audio.preprocess import AudioPreprocessor
from src.data.dataset import ASVSpoofDataset, BalancedClassSampler
from src.forensics.gradcam import AudioExplainabilityEngine
from src.forensics.spectral_rules import ForensicSpectralInspector
from src.inference import DeepfakePredictor
from src.models.sonexa import SonexaModel
from src.training.losses import AMSoftmaxLoss, SupConLoss
from src.training.metrics import calculate_eer, calculate_min_tdcf, calculate_partial_auc


def _sine(freq: float = 300.0, dur: float = 4.0, sr: int = 16000) -> np.ndarray:
    t = np.linspace(0.0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
    return 0.5 * np.sin(2.0 * np.pi * freq * t)


def test_preprocessor_resample_silence_and_chunking():
    prep = AudioPreprocessor()
    wav_48k = _sine(440.0, dur=6.0, sr=48000)
    resampled = prep.resample(wav_48k, orig_sr=48000)
    assert len(resampled) == 96000

    chunks = prep.process(wav_48k)
    assert chunks.ndim == 2 and chunks.shape[1] == 64000
    assert chunks.shape[0] >= 2

    # Pure silence should never be amplified.
    silent = np.full(16000, 1e-6, dtype=np.float32)
    silent_chunks = prep.process(silent)
    assert torch.allclose(silent_chunks, torch.zeros_like(silent_chunks))


def test_feature_extractors_and_augmentations():
    wav = torch.from_numpy(_sine(dur=4.0)).unsqueeze(0)
    lfcc = LFCCExtractor()(wav)
    mel = MelSpectrogramExtractor()(wav)
    assert lfcc.shape[0] == 1 and lfcc.shape[1] == 3 and lfcc.shape[2] == 20
    assert mel.shape[0] == 1 and mel.shape[1] == 128
    assert not torch.isnan(lfcc).any() and not torch.isnan(mel).any()

    rb = RawBoost(seed=42)
    codec = CodecSimulator(seed=42)
    raw_np = _sine(dur=2.0)
    for mode in (1, 2, 3, 4):
        aug = rb(raw_np, mode=mode)
        assert aug.shape == raw_np.shape and not np.isnan(aug).any()
    coded = codec(raw_np)
    assert coded.shape == raw_np.shape and not np.isnan(coded).any()


def test_speaker_disjoint_and_balanced_sampler():
    train = [{"speaker_id": "spk1", "label": 0}, {"speaker_id": "spk2", "label": 1}]
    val_ok = [{"speaker_id": "spk3", "label": 0}]
    assert_speaker_disjoint(train, val_ok)

    val_bad = [{"speaker_id": "spk1", "label": 1}]
    with pytest.raises(AssertionError):
        assert_speaker_disjoint(train, val_bad)

    labels = [0] + [1] * 9
    sampler = BalancedClassSampler(labels, num_samples=200)
    sampled = [labels[i] for i in sampler]
    ratio_bonafide = sampled.count(0) / len(sampled)
    assert 0.35 <= ratio_bonafide <= 0.65


@pytest.mark.parametrize("backend", ["lightcnn", "aasist"])
def test_models_gradients_and_losses(backend: str):
    model = SonexaModel(backend=backend, frontend="lightweight")
    x = torch.randn(2, 64000)
    y = torch.tensor([0, 1], dtype=torch.long)

    out = model(x)
    assert out["logits"].shape == (2, 2)
    assert out["cos_theta"].shape == (2, 2)
    assert out["embedding"].shape == (2, 128)
    norms = out["embedding"].norm(p=2, dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-4)

    am_loss = AMSoftmaxLoss(scale=30.0, margin=0.35)
    sc_loss = SupConLoss(temperature=0.07)
    loss = am_loss(out["cos_theta"], y) + 0.1 * sc_loss(out["embedding"], y)
    assert not torch.isnan(loss)
    loss.backward()

    has_grad = any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
    assert has_grad

    # SupCon edge case: no positive pairs in batch
    zero_sc = sc_loss(out["embedding"].detach(), torch.tensor([0, 1]))
    assert float(zero_sc.item()) == 0.0


def test_metrics_bounds():
    labels = np.array([0, 0, 0, 1, 1, 1])
    scores = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    eer, thresh = calculate_eer(scores, labels)
    tdcf = calculate_min_tdcf(scores, labels)
    pauc = calculate_partial_auc(scores, labels, max_fpr=0.05)

    assert 0.0 <= eer <= 100.0
    assert eer == 0.0
    assert 0.3 <= thresh <= 0.7
    assert tdcf >= 0.0
    assert 0.0 <= pauc <= 1.0


def test_forensics_gradcam_and_predictor():
    model = SonexaModel(backend="aasist", frontend="lightweight")
    predictor = DeepfakePredictor(model=model, threshold=0.5, device="cpu")
    wav_6s = _sine(330.0, dur=6.0, sr=16000)

    result = predictor.predict(wav_6s)
    assert result["verdict"] in {"BONAFIDE", "SPOOF"}
    assert 0.0 <= result["spoof_probability"] <= 1.0
    assert len(result["chunk_probabilities"]) >= 2
    assert result["spoof_probability"] == pytest.approx(max(result["chunk_probabilities"]))
    assert "hf_drop_db" in result["spectral_forensics"]

    mel, cam = AudioExplainabilityEngine(model).generate_cam(torch.from_numpy(_sine(dur=4.0)).unsqueeze(0))
    assert mel.shape[0] == 128 and cam.shape == mel.shape
    assert not np.isnan(cam).any()
    plt.close(result["gradcam_figure"])
