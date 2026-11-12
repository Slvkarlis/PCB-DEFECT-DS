"""Data for E000 / E000b (testing the "resolution collapse" diagnosis on PKU).

E000  : whole PKU photos (~3000 px), YOLO resizes them to 640 px -> the user's first attempt.
        data/processed/p1_pku_fullimg/{images,labels}/{train,val,test}  (hard links, no copy)
E000b : the SAME PKU boards, but as 640 px tiles of the 0.5x rescaled photos (positives only,
        so the only change is resolution/tiling, not negatives).
        data/processed/p1_tiles_v1/lists/{train_pku_neg00,val_pku_all,test_pku_all}.txt
"""
from __future__ import annotations

import os

import pandas as pd

from pcbdet.common.boxes import xyxy_to_cxcywh_norm
from pcbdet.common.paths import INTERIM, PROCESSED, ensure_dir
from pcbdet.data.export_yolo import build_list, write_list
from pcbdet.data.records import load_records
from pcbdet.data.taxonomy import Taxonomy


def main() -> None:
    tax = Taxonomy.load()
    cidx = tax.index
    out = PROCESSED / "p1_pku_fullimg"
    recs = [r for r in load_records(INTERIM / "records_final_pku.jsonl") if not r.meta.get("template")]
    lists = {"train": [], "val": [], "test": []}
    for r in recs:
        stem = r.image_id.split("/", 1)[1]
        img_dst = ensure_dir(out / "images" / r.split) / f"{stem}.jpg"
        lab_dst = ensure_dir(out / "labels" / r.split) / f"{stem}.txt"
        if not img_dst.exists():
            try:
                os.link(r.abspath, img_dst)
            except OSError:
                import shutil

                shutil.copy(r.abspath, img_dst)
        nb = xyxy_to_cxcywh_norm(r.boxes_array(), r.width, r.height)
        lab_dst.write_text("".join(f"{cidx[c]} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for (x, y, w, h), c in zip(nb, r.classes())),
                           encoding="utf-8")
        lists[r.split].append(f"./images/{r.split}/{stem}.jpg")
    for k, v in lists.items():
        write_list(sorted(v), out, k)
        print("fullimg", k, len(v))

    tiles = PROCESSED / "p1_tiles_v1"
    man = pd.read_csv(tiles / "manifest.csv")
    for name, split, ratio in [("train_pku_neg00", "train", 0.0), ("val_pku_all", "val", None), ("test_pku_all", "test", None)]:
        p = write_list(build_list(man, split, ratio, 42, sources=["pku"]), tiles, name)
        print(name, sum(1 for _ in open(p, encoding="utf-8")))


if __name__ == "__main__":
    main()
