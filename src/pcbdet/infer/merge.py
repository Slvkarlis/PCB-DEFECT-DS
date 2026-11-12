"""Merging detections coming from overlapping tiles.

A defect lying across a tile border is seen twice: completely in one tile, cut in the other.
Plain IoU-NMS often keeps both (a cut box has a low IoU with the full box). We therefore use
Intersection-over-Smaller (IoS): if the smaller box is mostly inside the bigger one they describe
the same defect. "Greedy NMM" (non-maximum MERGING, as in SAHI) then replaces the group by the union
box with the best score, so a defect cut into two halves is recovered as one box.
"""
from __future__ import annotations

import numpy as np


def _pairwise(a: np.ndarray, b: np.ndarray, metric: str) -> np.ndarray:
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    if metric == "ios":
        return inter / np.maximum(np.minimum(aa[:, None], ab[None, :]), 1e-9)
    return inter / np.maximum(aa[:, None] + ab[None, :] - inter, 1e-9)


def greedy_merge(boxes: np.ndarray, scores: np.ndarray, classes: np.ndarray, thr: float = 0.5,
                 metric: str = "ios", mode: str = "nmm", class_agnostic: bool = False, min_ratio: float = 0.0):
    """mode='nms' drops the overlapping lower-score boxes, mode='nmm' merges them into the union box.

    min_ratio (NMM only): a lower-score box is MERGED into the union only if its score is at least
    min_ratio x the group leader's score; weaker overlapping boxes are just suppressed. With
    min_ratio=0 (old behaviour) any near-zero-confidence large box that contains a confident small
    one swallows it into a giant union box (diagnosed 2026-11-11, JOURNAL P005)."""
    if len(boxes) == 0:
        return boxes, scores, classes
    order = np.argsort(-scores, kind="stable")
    boxes, scores, classes = boxes[order].copy(), scores[order], classes[order]
    keep_b, keep_s, keep_c = [], [], []
    alive = np.ones(len(boxes), bool)
    groups = [np.arange(len(boxes))] if class_agnostic else [np.where(classes == c)[0] for c in np.unique(classes)]
    for idx in groups:
        sub = boxes[idx]
        m = _pairwise(sub, sub, metric)
        for k, i in enumerate(idx):
            if not alive[i]:
                continue
            same = idx[(m[k] > thr) & alive[idx]]
            same = same[same != i]
            b = boxes[i].copy()
            grow = same[scores[same] >= min_ratio * scores[i]] if mode == "nmm" else same[:0]
            if len(grow):
                grp = boxes[np.concatenate([[i], grow])]
                b = np.array([grp[:, 0].min(), grp[:, 1].min(), grp[:, 2].max(), grp[:, 3].max()])
            alive[same] = False
            alive[i] = False
            keep_b.append(b)
            keep_s.append(scores[i])
            keep_c.append(classes[i])
    kb, ks, kc = np.array(keep_b).reshape(-1, 4), np.array(keep_s), np.array(keep_c)
    o = np.argsort(-ks, kind="stable")
    return kb[o], ks[o], kc[o]
