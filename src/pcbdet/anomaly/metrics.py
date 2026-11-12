"""Anomaly-detection metrics.

I-AUROC : image level, ROC AUC of image scores (normal=0 / anomalous=1).
P-AUROC : pixel level, ROC AUC over all pixels of all test images. Dominated by the huge number of
          normal pixels, so it stays high even for poor localisation of SMALL defects.
PRO     : per-region overlap (Bergmann et al.). For a threshold t, PRO(t) = mean over every connected
          defect region of the fraction of its pixels above t: each region counts the same, small or
          large. We integrate PRO over the false-positive-rate range [0, 0.3] and divide by 0.3.
"""
from __future__ import annotations

import cv2
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def image_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    return float(roc_auc_score(labels, scores))


def pixel_auroc(maps: list[np.ndarray], masks: list[np.ndarray], max_pixels: int = 20_000_000, seed: int = 0) -> float:
    y = np.concatenate([(m > 0).ravel() for m in masks])
    s = np.concatenate([a.ravel() for a in maps])
    if len(y) > max_pixels:  # uniform subsample keeps the AUROC estimate unbiased
        idx = np.random.default_rng(seed).choice(len(y), max_pixels, replace=False)
        y, s = y[idx], s[idx]
    return float(roc_auc_score(y, s))


def pro_auc(maps: list[np.ndarray], masks: list[np.ndarray], fpr_limit: float = 0.3, n_thr: int = 200) -> float:
    maps = np.stack(maps).astype(np.float32)
    masks = np.stack([(m > 0) for m in masks])
    # connected regions of every GT mask
    regions = []
    for i, m in enumerate(masks):
        n, lab = cv2.connectedComponents(m.astype(np.uint8), connectivity=8)
        for r in range(1, n):
            regions.append((i, lab == r))
    normal = ~masks
    n_normal = normal.sum()
    lo, hi = float(maps.min()), float(maps.max())
    thrs = np.linspace(hi, lo, n_thr)
    fprs, pros = [], []
    for t in thrs:
        above = maps >= t
        fpr = (above & normal).sum() / max(n_normal, 1)
        pro = np.mean([above[i][r].mean() for i, r in regions]) if regions else 0.0
        fprs.append(fpr)
        pros.append(pro)
        if fpr > fpr_limit:
            break
    fprs, pros = np.array(fprs), np.array(pros)
    # clip the curve at fpr_limit with linear interpolation
    if fprs[-1] > fpr_limit and len(fprs) > 1:
        f0, f1, p0, p1 = fprs[-2], fprs[-1], pros[-2], pros[-1]
        pros[-1] = p0 + (p1 - p0) * (fpr_limit - f0) / max(f1 - f0, 1e-12)
        fprs[-1] = fpr_limit
    return float(np.trapezoid(pros, fprs) / fpr_limit)


def threshold_for_fpr(scores_normal: np.ndarray, fpr: float) -> float:
    """Threshold that flags at most `fpr` of normal images (quantile of normal scores)."""
    return float(np.quantile(scores_normal, 1 - fpr))


def threshold_for_tpr(scores: np.ndarray, labels: np.ndarray, tpr: float) -> float:
    """Highest threshold reaching recall >= tpr on labelled data."""
    f, t, th = roc_curve(labels, scores)
    ok = np.where(t >= tpr)[0]
    return float(th[ok[0]]) if len(ok) else float(scores.min())
