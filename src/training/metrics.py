"""Anti-spoofing evaluation metrics: EER, min-tDCF, and low-FPR partial AUC."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def calculate_eer(scores: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """Compute Equal Error Rate (%) and operating threshold.

    Convention: 0 = bonafide, 1 = spoof, and higher scores indicate spoof.
    """
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    if len(np.unique(labels)) < 2:
        return 0.0, 0.5

    fpr, tpr, thresholds = roc_curve(labels, scores, pos_label=1)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fnr - fpr)))
    eer = 0.5 * (fpr[idx] + fnr[idx]) * 100.0
    threshold = float(thresholds[idx])
    return float(eer), threshold


def calculate_min_tdcf(
    scores: np.ndarray,
    labels: np.ndarray,
    p_target: float = 0.9405,
    p_non: float = 0.0095,
    p_spoof: float = 0.05,
    c_miss: float = 1.0,
    c_fa: float = 10.0,
    c_fa_asv: float = 10.0,
    c_miss_asv: float = 1.0,
    p_miss_asv: float = 0.01,
    p_fa_asv: float = 0.01,
) -> float:
    """Compute ASVspoof 2019 LA normalized minimum tandem Detection Cost Function."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    if len(np.unique(labels)) < 2:
        return 0.0

    # In roc_curve(pos_label=1): fpr = P_fa_cm (bonafide flagged as spoof = CM miss of bonafide),
    # fnr = P_miss_cm (spoof accepted as bonafide = CM false alarm for spoofs).
    fpr, tpr, _ = roc_curve(labels, scores, pos_label=1)
    p_miss_cm = fpr
    p_fa_cm = 1.0 - tpr

    c1 = p_target * (c_miss - c_miss_asv * p_miss_asv) - p_non * c_fa_asv * p_fa_asv
    c2 = c_fa * p_spoof * (1.0 - p_fa_asv)
    c_default = min(c1, c2)
    if c_default <= 0:
        return 0.0

    tdcf = (c1 * p_miss_cm + c2 * p_fa_cm) / c_default
    return float(np.min(tdcf))


def calculate_partial_auc(
    scores: np.ndarray,
    labels: np.ndarray,
    max_fpr: float = 0.05,
) -> float:
    """Compute standardized partial ROC-AUC up to max_fpr (e.g., 5% false alarms)."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    if len(np.unique(labels)) < 2:
        return 0.5
    return float(roc_auc_score(labels, scores, max_fpr=max_fpr))
