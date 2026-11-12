"""Per-class confidence thresholds chosen for a TARGET RECALL on the validation split.

Missing a defect costs more than a false alarm, so instead of one global threshold (0.25 by default
in Ultralytics) we pick, for each class, the HIGHEST threshold whose validation recall is still
>= target. Classes that are easy get a high threshold (few false alarms); hard classes get a low one.
"""
from __future__ import annotations

import numpy as np

from pcbdet.eval.detection import ImageEval, build_table, conf_for_recall, precision_at, recall_at


def per_class_thresholds(images: list[ImageEval], class_names: list[str], classes: list[str], target: float = 0.9,
                         iou_index: int = 0, floor: float = 0.01) -> dict[str, dict]:
    """iou_index 0 = IoU 0.1 ("defect found"), 1 = IoU 0.5."""
    cid = {n: i for i, n in enumerate(class_names)}
    out = {}
    for c in classes:
        if c not in cid:
            continue
        tab = build_table(images, [cid[c]])
        n_gt = int((~tab.gt_ignore).sum())
        if n_gt == 0:
            continue
        t = max(conf_for_recall(tab, target, iou_index), floor)
        out[c] = {"threshold": round(float(t), 4), "val_recall": round(recall_at(tab, t, iou_index), 4),
                  "val_precision": round(precision_at(tab, t, iou_index), 4), "n_gt_val": n_gt,
                  "max_recall": round(recall_at(tab, 1e-9, iou_index), 4)}
    return out


def apply_thresholds(scores: np.ndarray, classes: np.ndarray, class_names: list[str], th: dict[str, dict],
                     default: float = 0.25) -> np.ndarray:
    t = np.array([th.get(class_names[c], {}).get("threshold", default) for c in classes]) if len(classes) else np.zeros(0)
    return scores >= t
