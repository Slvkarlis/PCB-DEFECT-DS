"""DsPCBSD+ (Lv et al., Scientific Data 2024). Figshare 10.6084/m9.figshare.24970329, CC BY 4.0.

Layout: Data_COCO/{train2017,val2017}/*.jpg + annotations/instances_{split}2017.json
9 classes: SH SP SC OP MB HB CS CFO BMFO. Images are 226x226 crops from an AOI line-scan system
(a few are 108x108). The original split is a random 8:2 split *per image*.
"""
from __future__ import annotations

import re
from pathlib import Path

from pcbdet.common.io import read_json
from pcbdet.data.records import Box, ImageRecord, rel_to_root

SOURCE = "dspcbsd"


def prefix_of(file_name: str) -> str:
    m = re.match(r"^([A-Za-z]+)_", file_name)
    if m:
        return m.group(1)
    if file_name.startswith("AAA"):
        return "AAA"
    return "none"


def load(raw_dir: str | Path) -> list[ImageRecord]:
    raw_dir = Path(raw_dir)
    records: list[ImageRecord] = []
    for split in ("train", "val"):
        coco = read_json(raw_dir / "Data_COCO" / "annotations" / f"instances_{split}2017.json")
        cats = {c["id"]: c["name"] for c in coco["categories"]}
        by_img: dict[int, list[dict]] = {}
        for a in coco["annotations"]:
            by_img.setdefault(a["image_id"], []).append(a)
        for im in coco["images"]:
            fn = im["file_name"]
            boxes = []
            for a in by_img.get(im["id"], []):
                x, y, w, h = a["bbox"]
                name = cats[a["category_id"]]
                boxes.append(Box(x, y, x + w, y + h, cls=name, src_cls=name))
            stem = Path(fn).stem
            records.append(
                ImageRecord(
                    image_id=f"{SOURCE}/{stem}",
                    source=SOURCE,
                    path=rel_to_root(raw_dir / "Data_COCO" / f"{split}2017" / fn),
                    width=int(im["width"]),
                    height=int(im["height"]),
                    boxes=boxes,
                    meta={"orig_split": split, "prefix": prefix_of(fn), "file_name": fn},
                )
            )
    return records
