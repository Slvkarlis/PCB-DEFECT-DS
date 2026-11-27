"""PKU-Market-PCB (Huang & Wei, 2019). PCB_DATASET.zip from the authors' Dropbox link.

- 693 annotated images (VOC XML) of 10 boards, 6 synthetic defect types.
- PCB_USED/: the 10 defect-free reference boards (01, 04..12) -> perfect negatives / references.
- rotation/: rotated copies of the 693 images WITHOUT annotations -> ignored (leakage risk).
File names: "<board>_<defect_type>_<k>.jpg", e.g. 01_missing_hole_01.jpg -> board "01".
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image

from pcbdet.data.records import Box, ImageRecord, rel_to_root

SOURCE = "pku"


def board_of(file_name: str) -> str:
    return Path(file_name).stem.split("_")[0]


def load(raw_dir: str | Path, include_templates: bool = True) -> list[ImageRecord]:
    root = Path(raw_dir) / "PCB_DATASET"
    records: list[ImageRecord] = []
    for xml_path in sorted((root / "Annotations").glob("*/*.xml")):
        folder = xml_path.parent.name  # e.g. Missing_hole
        r = ET.parse(xml_path).getroot()
        fn = r.find("filename").text.strip()
        img_path = root / "images" / folder / fn
        if not img_path.exists():
            cands = list((root / "images" / folder).glob(Path(fn).stem + ".*"))
            if not cands:
                raise FileNotFoundError(img_path)
            img_path = cands[0]
        w_xml = int(r.find("size/width").text)
        h_xml = int(r.find("size/height").text)
        with Image.open(img_path) as im:
            w, h = im.size
        boxes = []
        for o in r.findall("object"):
            bb = o.find("bndbox")
            x1, y1, x2, y2 = (float(bb.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax"))
            name = o.find("name").text.strip().lower()
            boxes.append(Box(x1, y1, x2, y2, cls=name, src_cls=name))
        records.append(
            ImageRecord(
                image_id=f"{SOURCE}/{Path(fn).stem}",
                source=SOURCE,
                path=rel_to_root(img_path),
                width=w,
                height=h,
                boxes=boxes,
                group=f"pku_board_{board_of(fn)}",
                meta={"defect_folder": folder, "xml_size": [w_xml, h_xml], "template": False},
            )
        )
    if include_templates:
        for p in sorted((root / "PCB_USED").glob("*.JPG")):
            with Image.open(p) as im:
                w, h = im.size
            records.append(
                ImageRecord(
                    image_id=f"{SOURCE}/template_{p.stem}",
                    source=SOURCE,
                    path=rel_to_root(p),
                    width=w,
                    height=h,
                    boxes=[],
                    group=f"pku_board_{p.stem}",
                    meta={"template": True},
                )
            )
    return records
