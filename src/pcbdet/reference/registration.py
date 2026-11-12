"""Image registration (alignment) of a test image onto a reference ("golden") image.

Two stages:
 1. coarse: ORB keypoints + brute-force matching + RANSAC similarity/affine estimation
    (robust to large shifts and rotations, insensitive to small defects since RANSAC ignores outliers)
 2. fine: ECC (Enhanced Correlation Coefficient) maximisation, sub-pixel affine refinement
Returns a 2x3 affine matrix mapping test pixels -> reference pixels.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Registration:
    M: np.ndarray            # 2x3 affine, test -> reference
    ok: bool
    inliers: int
    ecc: float               # final correlation coefficient (1 = perfect)

    def warp(self, img: np.ndarray, shape_hw: tuple[int, int], border=cv2.BORDER_REPLICATE) -> np.ndarray:
        return cv2.warpAffine(img, self.M, (shape_hw[1], shape_hw[0]), flags=cv2.INTER_LINEAR, borderMode=border)


def _gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def coarse_orb(test: np.ndarray, ref: np.ndarray, n_features: int = 4000, work: int = 1024) -> tuple[np.ndarray | None, int]:
    g1, g2 = _gray(test), _gray(ref)
    s = work / max(g2.shape)
    a = cv2.resize(g1, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    b = cv2.resize(g2, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    orb = cv2.ORB_create(n_features)
    k1, d1 = orb.detectAndCompute(a, None)
    k2, d2 = orb.detectAndCompute(b, None)
    if d1 is None or d2 is None or len(k1) < 10 or len(k2) < 10:
        return None, 0
    matches = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(d1, d2)
    if len(matches) < 10:
        return None, 0
    p1 = np.float32([k1[m.queryIdx].pt for m in matches])
    p2 = np.float32([k2[m.trainIdx].pt for m in matches])
    M, inl = cv2.estimateAffinePartial2D(p1, p2, method=cv2.RANSAC, ransacReprojThreshold=3.0, maxIters=5000)
    if M is None:
        return None, 0
    M = M.copy()
    M[:, 2] /= s  # back to full resolution (linear part is scale invariant)
    return M, int(inl.sum())


def refine_ecc(test: np.ndarray, ref: np.ndarray, M0: np.ndarray, work: int = 1024, iters: int = 100) -> tuple[np.ndarray, float]:
    g1, g2 = _gray(test).astype(np.float32), _gray(ref).astype(np.float32)
    s = work / max(g2.shape)
    a = cv2.GaussianBlur(cv2.resize(g1, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), (5, 5), 0)
    b = cv2.GaussianBlur(cv2.resize(g2, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), (5, 5), 0)
    # ECC estimates ref->test warp for findTransformECC(template=ref, input=test)
    Minv = cv2.invertAffineTransform(M0).astype(np.float32)
    Minv[:, 2] *= s
    try:
        cc, W = cv2.findTransformECC(b, a, Minv, cv2.MOTION_AFFINE,
                                     (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iters, 1e-6), None, 5)
    except cv2.error:
        return M0, float("nan")
    W[:, 2] /= s
    return cv2.invertAffineTransform(W), float(cc)


def register(test: np.ndarray, ref: np.ndarray, fine: bool = True) -> Registration:
    M, inl = coarse_orb(test, ref)
    if M is None:
        M, inl = np.float32([[1, 0, 0], [0, 1, 0]]), 0
    ecc = float("nan")
    if fine:
        M, ecc = refine_ecc(test, ref, M)
    ok = inl >= 15 or (not np.isnan(ecc) and ecc > 0.8)
    return Registration(np.asarray(M, np.float32), ok, inl, ecc)
