"""Physical scale (pixels per millimetre) estimation for PCB images.

Two complementary image-based estimators:

1. `pitch_px_per_mm`: through-hole pads are almost always placed on the 2.54 mm (100 mil) grid
   (DIP ICs, pin headers). We detect circular pads with a Hough transform, take each pad's
   nearest-neighbour distance and use the mode of that distribution as "one pitch".
   px/mm = pitch_px / 2.54. Works on PKU (solder-masked boards) and on PCB-Defect.

2. `trace_width_px`: typical conductor width, from a copper mask -> distance transform evaluated
   on the skeleton (2 * distance = local width). The mode of the widths is the dominant trace width.
   Needs a copper mask, whose colour model depends on the board family (see COPPER_MODES).

Both are heuristics: every value used by the pipeline is checked visually (see reports/audit).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial import cKDTree

PITCH_MM = 2.54


@dataclass
class PitchEstimate:
    px_per_mm: float | None
    pitch_px: float | None
    support: int          # number of pads whose NN distance falls in the modal bin (+-1 bin)
    n_circles: int
    circles: np.ndarray   # (N, 3) x, y, r

    @property
    def ok(self) -> bool:
        return self.px_per_mm is not None and self.support >= 8


def detect_circles(gray: np.ndarray, r_min: int, r_max: int, param2: int = 25) -> np.ndarray:
    c = cv2.HoughCircles(
        cv2.medianBlur(gray, 5), cv2.HOUGH_GRADIENT, dp=1, minDist=max(2 * r_min, 8),
        param1=100, param2=param2, minRadius=r_min, maxRadius=r_max,
    )
    return np.zeros((0, 3)) if c is None else c[0]


def pitch_px_per_mm(img_bgr: np.ndarray, r_min: int | None = None, r_max: int | None = None,
                    bin_px: float = 2.0, pitch_mm: float = PITCH_MM) -> PitchEstimate:
    """Estimate px/mm from the modal nearest-neighbour distance between circular pads."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    big = max(gray.shape)
    r_min = r_min or max(4, int(big * 0.005))
    r_max = r_max or max(r_min + 4, int(big * 0.016))
    c = detect_circles(gray, r_min, r_max)
    if len(c) < 6:
        return PitchEstimate(None, None, 0, len(c), c)
    d, _ = cKDTree(c[:, :2]).query(c[:, :2], k=2)
    d = d[:, 1]
    lo = 2 * r_min  # pads cannot be closer than one diameter
    bins = np.arange(lo, d.max() + bin_px, bin_px)
    if len(bins) < 2:
        return PitchEstimate(None, None, 0, len(c), c)
    h, e = np.histogram(d, bins=bins)
    i = int(np.argmax(h))
    sel = (d >= e[max(i - 1, 0)]) & (d < e[min(i + 2, len(e) - 1)])
    pitch = float(np.median(d[sel]))
    return PitchEstimate(pitch / pitch_mm, pitch, int(sel.sum()), len(c), c)


# ----------------------------------------------------------------------------- trace width
COPPER_MODES = {
    # board family -> how to get a copper mask with Otsu
    "bright_gray": ("gray", False),   # bare copper brighter than laminate (DsPCBSD+)
    "dark_gray": ("gray", True),      # binarized images where copper is black (DeepPCB)
    "red_lab_a": ("lab_a", False),    # reddish copper on yellow/green FR4 without mask (PCB-Defect)
}


def copper_mask(img_bgr: np.ndarray, mode: str) -> np.ndarray:
    channel, invert = COPPER_MODES[mode]
    if channel == "gray":
        ch = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    elif channel == "lab_a":
        ch = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)[:, :, 1]
    else:
        raise ValueError(mode)
    _, m = cv2.threshold(cv2.GaussianBlur(ch, (3, 3), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = m > 0
    return ~m if invert else m


def local_widths(mask: np.ndarray, min_w: float = 2.0) -> np.ndarray:
    from skimage.morphology import skeletonize

    dt = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    sk = skeletonize(mask)
    w = 2.0 * dt[sk]
    return w[w >= min_w]


def hist_mode(values: np.ndarray, bin_w: float = 1.0) -> float:
    if len(values) == 0:
        return float("nan")
    h, e = np.histogram(values, bins=np.arange(0, max(values.max(), 10) + bin_w, bin_w))
    return float(e[np.argmax(h)] + bin_w / 2)


def trace_width_px(img_bgr: np.ndarray, mode: str) -> tuple[float, float, float]:
    """Return (modal width, median width, copper fraction) in pixels for one image."""
    m = copper_mask(img_bgr, mode)
    w = local_widths(m)
    return hist_mode(w), float(np.median(w)) if len(w) else float("nan"), float(m.mean())
