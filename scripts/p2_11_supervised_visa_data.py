"""Part 2, step 11a: supervised instance-segmentation data for VisA pcb1..pcb4 (reuses Part 1 tiling).

Training data = half A only (half B stays untouched for the final comparison):
  half A anomalous + normal images -> 80 % train / 20 % val (stratified by category and type)
  + 100 normal TRAIN images per category as extra negatives (normal boards are cheap to collect)
Each image is rescaled (x0.75, ~1050 px) and cut into 640 px tiles with 20 % overlap; the defect mask
is cut the same way and every connected region becomes one YOLO-seg polygon (class 0 "anomaly").
Output: data/processed/p2_visa_seg/{images,labels}/{train,val}, list_train.txt, list_val.txt
"""
from __future__ import annotations

import random
import shutil

import cv2
import numpy as np

from pcbdet.common.paths import INTERIM, PROCESSED, ROOT, ensure_dir
from pcbdet.data.export_yolo import write_list
from pcbdet.data.records import load_records
from pcbdet.data.tiling import GRAY, resize, tile_starts

FACTOR, TILE, OVERLAP = 0.75, 640, 0.2
OUT = PROCESSED / "p2_visa_seg"


def polygons(mask_tile: np.ndarray, min_area: float = 4.0) -> list[np.ndarray]:
    cs, _ = cv2.findContours(mask_tile.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in cs:
        if cv2.contourArea(c) < min_area or len(c) < 3:
            continue
        c = cv2.approxPolyDP(c, 0.8, True)
        if len(c) >= 3:
            out.append(c.reshape(-1, 2))
    return out


def export(r, split: str, rows: list) -> None:
    img = resize(cv2.imread(str(r.abspath), cv2.IMREAD_COLOR), FACTOR)
    H, W = img.shape[:2]
    mask = np.zeros((H, W), np.uint8)
    if r.meta.get("mask"):
        m = cv2.imread(str(ROOT / r.meta["mask"]), cv2.IMREAD_GRAYSCALE)
        mask = cv2.resize((m > 0).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
    stem = r.image_id.replace("/", "__")
    for y0 in tile_starts(H, TILE, OVERLAP):
        for x0 in tile_starts(W, TILE, OVERLAP):
            t = np.full((TILE, TILE, 3), GRAY, np.uint8)
            crop = img[y0:y0 + TILE, x0:x0 + TILE]
            t[:crop.shape[0], :crop.shape[1]] = crop
            mt = np.zeros((TILE, TILE), np.uint8)
            mc = mask[y0:y0 + TILE, x0:x0 + TILE]
            mt[:mc.shape[0], :mc.shape[1]] = mc
            tid = f"{stem}__x{x0}_y{y0}"
            ip = ensure_dir(OUT / "images" / split) / f"{tid}.jpg"
            lp = ensure_dir(OUT / "labels" / split) / f"{tid}.txt"
            cv2.imwrite(str(ip), t, [cv2.IMWRITE_JPEG_QUALITY, 95])
            lines = []
            for poly in polygons(mt):
                pts = " ".join(f"{x / TILE:.5f} {y / TILE:.5f}" for x, y in poly)
                lines.append(f"0 {pts}")
            lp.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            rows.append((split, f"./images/{split}/{tid}.jpg", len(lines)))


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    recs = load_records(INTERIM / "records_visa.jsonl")
    rng = random.Random(42)
    assign = {}
    for cat in ["pcb1", "pcb2", "pcb3", "pcb4"]:
        a = [r for r in recs if r.meta["category"] == cat and r.split == "test_a"]
        by = {}
        for r in a:
            key = r.meta["types"][0] if r.meta["types"] else "normal"
            by.setdefault(key, []).append(r)
        for key, rs in by.items():
            rs = sorted(rs, key=lambda r: r.image_id)
            rng.shuffle(rs)
            n_val = max(1, round(0.2 * len(rs))) if len(rs) > 2 else 0
            for k, r in enumerate(rs):
                assign[r.image_id] = "val" if k < n_val else "train"
        normals = sorted([r for r in recs if r.meta["category"] == cat and r.split == "train"], key=lambda r: r.image_id)
        for r in rng.sample(normals, 100):
            assign[r.image_id] = "train"
    rows = []
    for r in recs:
        if r.image_id in assign:
            export(r, assign[r.image_id], rows)
    for split in ("train", "val"):
        paths = [p for s, p, _ in rows if s == split]
        write_list(paths, OUT, split)
        n_pos = sum(1 for s, _, n in rows if s == split and n > 0)
        print(split, "tiles", len(paths), "positive tiles", n_pos, "images", sum(1 for v in assign.values() if v == split))


if __name__ == "__main__":
    main()
