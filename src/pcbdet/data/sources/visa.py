"""VisA (Zou et al., ECCV 2022), Amazon S3 VisA_20220922.tar, CC BY 4.0 — categories pcb1..pcb4.

Official "1cls" split: ~900 normal train images per category; test = ~100 normal + 100 anomalous.
Anomalous images have a pixel mask (values > 0 = defect; pcb4 masks hold several region ids).
Anomaly types (image_anno.csv "label"): pcb1-3 melt / missing / scratch / bent;
pcb4 missing / extra / wrong place / damage / burnt / scratch (an image can carry several types).

For Part 2 we additionally cut the official test set into two halves, stratified by anomaly type:
  half "A" (test_a) -> training of the supervised model, threshold choice, fusion weights
  half "B" (test_b) -> final comparison of the three approaches (never used for any choice)
Boxes are derived from connected components of the mask (one box per component).
"""
from __future__ import annotations

import csv
import random
from pathlib import Path

import cv2
import numpy as np

from pcbdet.data.records import Box, ImageRecord, rel_to_root

SOURCE = "visa"
CATEGORIES = ["pcb1", "pcb2", "pcb3", "pcb4"]


def _types(label_field: str) -> list[str]:
    return [t.strip().strip('"') for t in label_field.replace('"', "").split(",") if t.strip()]


def mask_boxes(mask: np.ndarray, min_area: int = 4) -> list[list[float]]:
    n, lab, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if a >= min_area:
            out.append([float(x), float(y), float(x + w), float(y + h)])
    return out


def load(raw_dir: str | Path, seed: int = 42, with_boxes: bool = True) -> list[ImageRecord]:
    root = Path(raw_dir)
    # anomaly type per image from image_anno.csv
    types = {}
    for c in CATEGORIES:
        with open(root / c / "image_anno.csv", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                types[row["image"]] = _types(row["label"])
    records = []
    with open(root / "split_csv" / "1cls.csv", newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["object"] in CATEGORIES]
    for c in CATEGORIES:
        rows_c = [r for r in rows if r["object"] == c]
        # stratified halves of the official test set (by first anomaly type; normals apart)
        rng = random.Random(f"{seed}-{c}")
        half = {}
        test = [r for r in rows_c if r["split"] == "test"]
        groups: dict[str, list] = {}
        for r in test:
            key = "normal" if r["label"] == "normal" else (types.get(r["image"], ["?"]) or ["?"])[0]
            groups.setdefault(key, []).append(r["image"])
        for key, ims in groups.items():
            ims = sorted(ims)
            rng.shuffle(ims)
            for k, im in enumerate(ims):
                half[im] = "test_a" if k % 2 == 0 else "test_b"
        for r in rows_c:
            img_p = root / r["image"]
            h, w = cv2.imread(str(img_p), cv2.IMREAD_GRAYSCALE).shape if with_boxes else (0, 0)
            boxes = []
            mask_rel = r["mask"] or None
            if r["label"] == "anomaly" and with_boxes and mask_rel:
                m = cv2.imread(str(root / mask_rel), cv2.IMREAD_GRAYSCALE)
                t = types.get(r["image"], ["anomaly"])
                for b in mask_boxes(m):
                    boxes.append(Box(*b, cls="anomaly", src_cls="|".join(t)))
            split = "train" if r["split"] == "train" else half[r["image"]]
            records.append(ImageRecord(
                image_id=f"{SOURCE}/{c}/{Path(r['image']).stem}_{r['label']}",
                source=SOURCE, path=rel_to_root(img_p), width=w, height=h, boxes=boxes,
                group=c, split=split,
                meta={"category": c, "label": r["label"], "types": types.get(r["image"], []),
                      "mask": rel_to_root(root / mask_rel) if mask_rel else None, "template": r["label"] == "normal"}))
    return records
