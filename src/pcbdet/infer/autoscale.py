"""Automatic scale estimation for an image of an UNKNOWN board.

Idea: defect sizes follow the conductor geometry far better than millimetres do (audit, JOURNAL D006).
After the training normalisation, traces are ~8-15 px wide in every source. So for a new image we
measure its dominant trace width w and rescale by  factor = TARGET_TRACE_PX / w.

Trace width without knowing the board colours: for several channels (gray, Lab a*) and both
polarities we binarise with Otsu, keep only ELONGATED connected structures (skeleton length much
larger than their width: traces, not dots of a copper pour or noise), compute local widths
(2 x distance transform on the skeleton) and keep candidates with a clear peak. The thinnest
well-peaked line structure is taken as the trace width.
Tuned on the training sources only (where the correct factor is known), never on PCB-Defect labels.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from pcbdet.data.scale import hist_mode

TARGET_TRACE_PX = 12.0


@dataclass
class ScaleEstimate:
    factor: float | None
    trace_px: float | None
    channel: str | None
    polarity: str | None
    peakedness: float
    candidates: list


def _channels(img: np.ndarray) -> dict[str, np.ndarray]:
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    return {"gray": cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), "lab_a": lab[:, :, 1]}


def line_widths(mask: np.ndarray, min_w: float, elong: float) -> np.ndarray:
    """Local widths measured only on elongated components (skeleton length >= elong x median width)."""
    from skimage.morphology import skeletonize

    m = mask.astype(np.uint8)
    dt = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    sk = skeletonize(mask)
    n, lab = cv2.connectedComponents(m, connectivity=8)
    if n <= 1:
        return np.zeros(0)
    w = 2.0 * dt
    lab_sk = lab[sk]
    w_sk = w[sk]
    # per component: skeleton length and median width
    length = np.bincount(lab_sk, minlength=n)
    order = np.argsort(lab_sk, kind="stable")
    ws = np.split(w_sk[order], np.cumsum(length)[:-1])
    keep = np.zeros(n, bool)
    for c in range(1, n):
        if length[c] == 0:
            continue
        med = float(np.median(ws[c]))
        keep[c] = med >= min_w and length[c] >= elong * med
    sel = keep[lab_sk]
    out = w_sk[sel]
    return out[out >= min_w]


def estimate_trace_width(img: np.ndarray, max_side: int = 2500, min_w: float = 3.0, elong: float = 8.0) -> ScaleEstimate:
    h, w = img.shape[:2]
    pre = 1.0
    if max(h, w) > max_side:  # work on a reduced copy for speed, rescale the result
        pre = max_side / max(h, w)
        img = cv2.resize(img, (int(w * pre), int(h * pre)), interpolation=cv2.INTER_AREA)
    cands = []
    for name, ch in _channels(img).items():
        if ch.std() < 4:  # flat channel, no information
            continue
        _, m = cv2.threshold(cv2.GaussianBlur(ch, (3, 3), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        m = m > 0
        for pol, mask in (("bright", m), ("dark", ~m)):
            frac = float(mask.mean())
            if not 0.03 < frac < 0.7:
                continue
            mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) > 0
            ws = line_widths(mask, min_w=min_w * pre, elong=elong)
            if len(ws) < 200:
                continue
            mode = hist_mode(ws, bin_w=max(1.0, 1.0 * pre))
            peak = float(np.mean(np.abs(ws - mode) <= 0.25 * mode))
            cands.append(dict(channel=name, polarity=pol, frac=frac, mode=mode / pre, peak=peak, n=len(ws)))
    good = [c for c in cands if c["peak"] >= 0.2]
    if not good:
        return ScaleEstimate(None, None, None, None, 0.0, cands)
    best = min(good, key=lambda c: c["mode"])
    return ScaleEstimate(TARGET_TRACE_PX / best["mode"], best["mode"], best["channel"], best["polarity"], best["peak"], cands)


def estimate_factor(img: np.ndarray, default: float = 1.0, clamp=(0.1, 4.0)) -> float:
    est = estimate_trace_width(img)
    if est.factor is None:
        return default
    return float(np.clip(est.factor, *clamp))


def calibrate(images: list[np.ndarray], default: float = 1.0) -> tuple[float, list[float]]:
    """One factor for a whole station: median of the per-image estimates (robust to outliers)."""
    fs = [estimate_factor(im, default=np.nan) for im in images]
    good = [f for f in fs if np.isfinite(f)]
    return (float(np.median(good)) if good else default), fs
