"""Step 2a (Part 1): visual verification of the class correspondence table.

For every unified class, one montage with one row per source (8 random crops each, context x3).
Output: results/audit/taxonomy/<unified_class>.jpg
"""
from __future__ import annotations

import random

import cv2
import numpy as np

from pcbdet.common.paths import INTERIM, REPORTS, ensure_dir
from pcbdet.data.records import load_records
from pcbdet.data.taxonomy import Taxonomy
from pcbdet.viz.sheets import crop_with_box, grid, imread_cached

SOURCES = ["dspcbsd", "pku", "deeppcb", "pcbdefect"]


def main() -> None:
    tax = Taxonomy.load()
    out = ensure_dir(REPORTS / "audit" / "taxonomy")
    recs = {s: tax.apply(load_records(INTERIM / f"records_audit_{s}.jsonl")) for s in SOURCES}
    all_cls = list(tax.classes) + ["missing_pad"]
    for c in all_cls:
        rows = []
        for s in SOURCES:
            items = [(r, b) for r in recs[s] for b in r.boxes if b.cls == c]
            if not items:
                continue
            rng = random.Random(1)
            tiles = []
            for r, b in rng.sample(items, min(8, len(items))):
                img = imread_cached(r.abspath)
                src = f"{s}:{b.src_cls}"[:18]
                tiles.append(crop_with_box(img, b.xyxy, context=3.0, thumb=150, label=f"{src} {int(b.w)}x{int(b.h)}"))
            rows.append(grid(tiles, 8))
        if rows:
            w = max(r.shape[1] for r in rows)
            rows = [np.pad(r, ((0, 0), (0, w - r.shape[1]), (0, 0))) for r in rows]
            img = grid([np.vstack(rows)], 1, f"unified class: {c}  (one row per source)")
            cv2.imwrite(str(out / f"{c}.jpg"), img)
            print("wrote", c, len(rows), "sources")


if __name__ == "__main__":
    main()
