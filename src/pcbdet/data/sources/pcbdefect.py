"""PCB-Defect (Rashid et al., Data in Brief 2025), Mendeley 10.17632/vdj74sngvn.1, CC BY 4.0.

230 flatbed scans (HP ScanJet, 1600 dpi setting) of hand-made single-layer boards (toner transfer +
ferric-chloride etching, no solder mask). 6 classes. COCO json exported by Roboflow (category id 0
"detecting-pcb-defects" is an unused super-category). The original file name (extra.name, e.g.
"61-1-4.png") starts with the layout id -> used as group.

FINAL TEST ONLY: never used for training, model selection or threshold tuning.
"""
from __future__ import annotations

from pathlib import Path

from pcbdet.common.io import read_json
from pcbdet.data.records import Box, ImageRecord, rel_to_root

SOURCE = "pcbdefect"


def load(raw_dir: str | Path) -> list[ImageRecord]:
    root = Path(raw_dir) / "PCB_Defect"
    coco = read_json(root / "annotation" / "_annotations.coco.json")
    cats = {c["id"]: c["name"] for c in coco["categories"] if c["id"] != 0}
    by_img: dict[int, list[dict]] = {}
    for a in coco["annotations"]:
        by_img.setdefault(a["image_id"], []).append(a)
    records = []
    for im in sorted(coco["images"], key=lambda i: i["file_name"]):
        boxes = []
        for a in by_img.get(im["id"], []):
            if a["category_id"] not in cats:
                continue
            x, y, w, h = a["bbox"]
            name = cats[a["category_id"]]
            boxes.append(Box(x, y, x + w, y + h, cls=name, src_cls=name))
        orig = im.get("extra", {}).get("name", "")
        layout = orig.split("-")[0] if orig else "unknown"
        records.append(
            ImageRecord(
                image_id=f"{SOURCE}/{Path(im['file_name']).stem}",
                source=SOURCE,
                path=rel_to_root(root / "images" / im["file_name"]),
                width=int(im["width"]),
                height=int(im["height"]),
                boxes=boxes,
                group=f"layout_{layout}",
                split="test",
                meta={"orig_name": orig},
            )
        )
    return records
