"""Golden-reference comparison.

golden = per-pixel MEDIAN of several aligned defect-free images (removes noise, dust, glare)
spread = per-pixel MAD (median absolute deviation) = how much a normal board varies there
anomaly map = colour difference |test - golden| / (spread + eps), smoothed
Pixels that vary a lot on normal boards (edges hit by small misalignment, reflective solder) are
down-weighted automatically; stable regions (laminate, silkscreen) become very sensitive.

Component-level checks on regions of interest (ROIs) of the golden image:
  presence  : normalised cross-correlation (NCC) test ROI vs golden ROI at the expected position
  shift     : position of the best NCC match in a search window around the expected position
  rotation  : NCC with the golden ROI rotated by 180 deg (inverted / reversed polarity part)
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from pcbdet.reference.registration import register


def to_lab(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)


@dataclass
class Golden:
    image: np.ndarray        # uint8 BGR median image
    lab: np.ndarray          # float32 Lab of the median
    spread: np.ndarray       # float32 per-pixel MAD in Lab (H, W)
    n: int


def build_golden(images: list[np.ndarray], ref_index: int = 0, fine: bool = True) -> Golden:
    ref = images[ref_index]
    H, W = ref.shape[:2]
    stack = []
    for im in images:
        r = register(im, ref, fine=fine)
        stack.append(r.warp(im, (H, W)))
    st = np.stack(stack).astype(np.float32)
    med = np.median(st, 0)
    labs = np.stack([to_lab(s.astype(np.uint8)) for s in st])
    lab_med = np.median(labs, 0)
    mad = np.median(np.abs(labs - lab_med[None]), 0)  # (H, W, 3)
    spread = np.linalg.norm(mad, axis=2)
    return Golden(med.astype(np.uint8), lab_med, spread, len(images))


def anomaly_map(test: np.ndarray, golden: Golden, eps: float = 2.0, blur_sigma: float = 2.0,
                use_spread: bool = True) -> tuple[np.ndarray, np.ndarray, object]:
    """Returns (map in golden coords, aligned test image, registration)."""
    H, W = golden.image.shape[:2]
    reg = register(test, golden.image)
    aligned = reg.warp(test, (H, W))
    d = np.linalg.norm(to_lab(aligned) - golden.lab, axis=2)
    if use_spread:
        d = d / (golden.spread + eps)
    if blur_sigma > 0:
        d = cv2.GaussianBlur(d, (0, 0), blur_sigma)
    return d.astype(np.float32), aligned, reg


def ncc(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float32).ravel()
    b = b.astype(np.float32).ravel()
    a -= a.mean()
    b -= b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum()) + 1e-6
    return float((a * b).sum() / den)


@dataclass
class ComponentCheck:
    roi: tuple[int, int, int, int]
    ncc_expected: float      # NCC at the expected place
    ncc_best: float          # best NCC in the search window
    shift: tuple[int, int]   # (dx, dy) of the best match
    ncc_rot180: float        # NCC of the 180-deg rotated golden ROI at the best place
    verdict: str             # ok | missing | shifted | rotated


def check_components(aligned: np.ndarray, golden: Golden, rois: list[tuple[int, int, int, int]], search: int = 24,
                     t_present: float = 0.6, t_shift_px: float = 4.0, rot_margin: float = 0.1) -> list[ComponentCheck]:
    g = cv2.cvtColor(golden.image, cv2.COLOR_BGR2GRAY)
    t = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
    H, W = g.shape
    out = []
    for (x1, y1, x2, y2) in rois:
        tpl = g[y1:y2, x1:x2]
        X1, Y1 = max(0, x1 - search), max(0, y1 - search)
        X2, Y2 = min(W, x2 + search), min(H, y2 + search)
        win = t[Y1:Y2, X1:X2]
        if win.shape[0] < tpl.shape[0] or win.shape[1] < tpl.shape[1] or tpl.size == 0:
            continue
        res = cv2.matchTemplate(win, tpl, cv2.TM_CCOEFF_NORMED)
        _, best, _, loc = cv2.minMaxLoc(res)
        dx, dy = loc[0] + X1 - x1, loc[1] + Y1 - y1
        n_exp = ncc(t[y1:y2, x1:x2], tpl)
        bx1, by1 = x1 + dx, y1 + dy
        n_rot = ncc(t[by1:by1 + tpl.shape[0], bx1:bx1 + tpl.shape[1]], np.rot90(tpl, 2))
        if best < t_present:
            verdict = "missing"
        elif n_rot > best + rot_margin or (n_rot > best - 0.02 and n_rot > n_exp + rot_margin):
            verdict = "rotated"
        elif np.hypot(dx, dy) > t_shift_px:
            verdict = "shifted"
        else:
            verdict = "ok"
        out.append(ComponentCheck((x1, y1, x2, y2), n_exp, float(best), (int(dx), int(dy)), n_rot, verdict))
    return out


def component_rois_from_image(img: np.ndarray, k: int = 5, min_area_frac: float = 1.5e-3, max_area_frac: float = 0.06,
                              min_side: int = 16, min_fill: float = 0.3, close_px: int = 15) -> list[tuple[int, int, int, int]]:
    """Candidate component regions on a golden image.

    1. background = colour cluster that dominates the image BORDER (VisA boards lie on a dark table)
    2. board      = largest non-background region (holes filled)
    3. components = inside the board, pixels whose cluster is neither background nor the board's
                    dominant colour (solder mask); thin silkscreen outlines are dropped with a
                    minimum side and a minimum fill ratio (area / bounding box).
    """
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    H, W = lab.shape[:2]
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, labels, _ = cv2.kmeans(lab.reshape(-1, 3), k, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    labels = labels.reshape(H, W)
    border = np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    bg = np.bincount(border, minlength=k).argmax()
    nonbg = (labels != bg).astype(np.uint8)
    nonbg = cv2.morphologyEx(nonbg, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    n, lab_cc, st, _ = cv2.connectedComponentsWithStats(nonbg, connectivity=8)
    if n <= 1:
        return []
    big = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    board = (lab_cc == big).astype(np.uint8)
    cs, _ = cv2.findContours(board, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    board = cv2.drawContours(np.zeros_like(board), cs, -1, 1, -1)
    # solder-mask colour = median of the board pixels; components = pixels far from it (Otsu on the
    # colour distance), merged with a closing so that a part with dark body + bright pads is one blob
    med = np.median(lab[board > 0], axis=0)
    dist = np.linalg.norm(lab - med, axis=2)
    d8 = np.clip(dist * (255.0 / max(dist[board > 0].max(), 1e-6)), 0, 255).astype(np.uint8)
    t, _ = cv2.threshold(d8[board > 0].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    inner = cv2.erode(board, np.ones((15, 15), np.uint8))  # ignore the board edge itself
    fg = ((d8 > t) & (inner > 0)).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((close_px, close_px), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    rois = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if min_area_frac * H * W <= a <= max_area_frac * H * W and min(w, h) >= min_side and a / (w * h) >= min_fill:
            pad = 4
            rois.append((int(max(0, x - pad)), int(max(0, y - pad)), int(min(W, x + w + pad)), int(min(H, y + h + pad))))
    return rois


def component_rois(golden: Golden, **kw) -> list[tuple[int, int, int, int]]:
    return component_rois_from_image(golden.image, **kw)
