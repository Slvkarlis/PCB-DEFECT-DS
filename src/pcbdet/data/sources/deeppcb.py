"""DeepPCB (Tang et al., 2019), GitHub tangsanli5201/DeepPCB, MIT license.

1,500 aligned (template, tested) pairs of 640x640 *binarized* images, linear-scan CCD ~48 px/mm.
Annotation line: x1,y1,x2,y2,type with type 1-open 2-short 3-mousebite 4-spur 5-copper 6-pin-hole.
Part of the defects were added artificially by the authors ("manually argument some artificial defects").
"""
from __future__ import annotations

import re
from pathlib import Path

from pcbdet.data.records import Box, ImageRecord, rel_to_root

SOURCE = "deeppcb"
TYPES = {1: "open", 2: "short", 3: "mousebite", 4: "spur", 5: "copper", 6: "pin-hole"}
PX_PER_MM = 48.0  # stated in the README


def _parse_list(list_file: Path) -> list[tuple[str, str]]:
    pairs = []
    for line in list_file.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) == 2:
            pairs.append((parts[0], parts[1]))
    return pairs


def load(raw_dir: str | Path, include_templates: bool = True) -> list[ImageRecord]:
    base = Path(raw_dir) / "DeepPCB-master" / "PCBData"
    records: list[ImageRecord] = []
    for orig_split, list_name in (("trainval", "trainval.txt"), ("test", "test.txt")):
        for img_rel, ann_rel in _parse_list(base / list_name):
            img_rel_p = Path(img_rel)
            stem = img_rel_p.stem
            test_img = base / img_rel_p.parent / f"{stem}_test.jpg"
            temp_img = base / img_rel_p.parent / f"{stem}_temp.jpg"
            group = img_rel_p.parts[0]  # e.g. group20085
            boxes = []
            for line in (base / ann_rel).read_text(encoding="utf-8").splitlines():
                vals = [v for v in re.split(r"[,\s]+", line.strip()) if v]
                if len(vals) != 5:
                    continue
                x1, y1, x2, y2, t = (int(float(v)) for v in vals)
                name = TYPES[t]
                boxes.append(Box(x1, y1, x2, y2, cls=name, src_cls=name))
            records.append(
                ImageRecord(
                    image_id=f"{SOURCE}/{stem}",
                    source=SOURCE,
                    path=rel_to_root(test_img),
                    width=640,
                    height=640,
                    boxes=boxes,
                    group=group,
                    px_per_mm=PX_PER_MM,
                    meta={"orig_split": orig_split, "template_path": rel_to_root(temp_img), "template": False},
                )
            )
            if include_templates:
                records.append(
                    ImageRecord(
                        image_id=f"{SOURCE}/template_{stem}",
                        source=SOURCE,
                        path=rel_to_root(temp_img),
                        width=640,
                        height=640,
                        boxes=[],
                        group=group,
                        px_per_mm=PX_PER_MM,
                        meta={"orig_split": orig_split, "template": True, "pair_of": f"{SOURCE}/{stem}"},
                    )
                )
    return records
