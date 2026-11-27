"""Component detection dataset: download RF100 "printed-circuit-board", audit it, export YOLO format.

Source: Hugging Face mirror Francesco/printed-circuit-board of Roboflow 100 "printed-circuit-board"
(https://universe.roboflow.com/object-detection/printed-circuit-board), licence "cc" on the card,
RF100 benchmark datasets are distributed under CC BY 4.0. Three parquet files (train/validation/test).

Steps
  1. download the parquet files to data/raw/rf100_pcb/ (sha256 recorded)
  2. audit: images, sizes, objects per class, box sizes, exact and near duplicates ACROSS splits
     (difference hash, Hamming <= 4), because Roboflow exports often contain augmented copies
  3. class mapping to the platform taxonomy (pcbdet.service.components):
       "printed-circuit-board" = RF100 super-category, never an object -> dropped
       "iC" -> "IC" (same thing, two spellings)  ;  "Unknown Unlabeled" -> dropped
  4. export YOLO (images/, labels/, data.yaml) to data/processed/components_rf100/ and a zip for Colab
     data_components.zip ; the official splits are kept, minus test/val images that duplicate train

Run: ./.venv/Scripts/python.exe -I scripts/plat_10_components_data.py
"""
from __future__ import annotations

import hashlib
import io
import json
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

from pcbdet.common.paths import PROCESSED, RAW, REPORTS, ensure_dir

BASE = "https://huggingface.co/datasets/Francesco/printed-circuit-board/resolve/main/data/"
FILES = {"train": "train-00000-of-00001-6fcfabd136e3bf98.parquet",
         "validation": "validation-00000-of-00001-647af68e048aed16.parquet",
         "test": "test-00000-of-00001-5fc0758f5ab0847a.parquet"}
RAW_NAMES = ["printed-circuit-board", "Button", "Capacitor", "Capacitor Jumper", "Clock", "Connector", "Diode", "EM",
             "Electrolytic Capacitor", "Ferrite Bead", "IC", "Inductor", "Jumper", "Led", "Pads", "Pins", "Resistor",
             "Resistor Jumper", "Resistor Network", "Switch", "Test Point", "Transistor", "Unknown Unlabeled", "iC"]
DROP = {"printed-circuit-board", "Unknown Unlabeled"}
MERGE = {"iC": "IC"}
NAMES = [n for n in RAW_NAMES if n not in DROP and n not in MERGE]  # final YOLO class list (21)
OUT = PROCESSED / "components_rf100"


SIZES = {"train": 53836230, "validation": 4702296, "test": 8655493}  # bytes, from the Hugging Face API listing


def download() -> dict:
    """Download to <file>.part, accept only a file of the expected size (a cut connection must not
    leave a truncated parquet that looks complete)."""
    d = ensure_dir(RAW / "rf100_pcb")
    sums = {}
    for split, f in FILES.items():
        p = d / f
        if p.exists() and p.stat().st_size != SIZES[split]:
            p.unlink()
        if not p.exists():
            print("download", f)
            part = p.with_suffix(".part")
            urllib.request.urlretrieve(BASE + f, part)
            if part.stat().st_size != SIZES[split]:
                raise SystemExit(f"{f}: incomplete download ({part.stat().st_size} / {SIZES[split]} bytes), retry")
            part.replace(p)
        sums[split] = hashlib.sha256(p.read_bytes()).hexdigest()
    return sums


def dhash(img: np.ndarray, n: int = 8) -> int:
    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (n + 1, n), interpolation=cv2.INTER_AREA)
    bits = (g[:, 1:] > g[:, :-1]).ravel()
    return int("".join("1" if b else "0" for b in bits), 2)


def main() -> None:
    sums = download()
    recs = []
    for split, f in FILES.items():
        t = pq.read_table(RAW / "rf100_pcb" / f).to_pylist()
        for r in t:
            img = cv2.imdecode(np.frombuffer(r["image"]["bytes"], np.uint8), cv2.IMREAD_COLOR)
            objs = r["objects"]
            boxes, cls = [], []
            for b, c in zip(objs["bbox"], objs["category"]):
                name = RAW_NAMES[c]
                if name in DROP:
                    continue
                name = MERGE.get(name, name)
                x, y, w, h = b  # COCO xywh, pixels
                if w <= 1 or h <= 1:
                    continue
                boxes.append([x, y, x + w, y + h])
                cls.append(name)
            recs.append(dict(split=split, image_id=r["image_id"], img=img, bytes=r["image"]["bytes"], boxes=boxes, cls=cls,
                             md5=hashlib.md5(r["image"]["bytes"]).hexdigest(), dh=dhash(img)))
    print({s: sum(r["split"] == s for r in recs) for s in FILES})

    # ---- duplicates across splits (exact md5 or dHash distance <= 4)
    train = [r for r in recs if r["split"] == "train"]
    tr_md5 = {r["md5"] for r in train}
    tr_dh = np.array([r["dh"] for r in train], dtype=np.uint64)

    def near_train(r) -> bool:
        if r["md5"] in tr_md5:
            return True
        x = np.bitwise_xor(tr_dh, np.uint64(r["dh"]))
        dist = np.array([bin(int(v)).count("1") for v in x])
        return bool((dist <= 4).any())

    dup = {s: [r["image_id"] for r in recs if r["split"] == s and near_train(r)] for s in ("validation", "test")}
    # duplicates inside train (augmented copies) - informative
    c = Counter(r["dh"] for r in train)
    train_dup_groups = sum(1 for v in c.values() if v > 1)

    # ---- audit
    audit = {"sha256": sums, "images": {s: sum(r["split"] == s for r in recs) for s in FILES},
             "image_sizes": Counter(f"{r['img'].shape[1]}x{r['img'].shape[0]}" for r in recs).most_common(8),
             "objects_per_class": {s: dict(Counter(c for r in recs if r["split"] == s for c in r["cls"]).most_common()) for s in FILES},
             "objects_per_image_median": float(np.median([len(r["cls"]) for r in recs])),
             "box_side_px_quantiles": {q: float(np.quantile([np.sqrt((b[2] - b[0]) * (b[3] - b[1])) for r in recs for b in r["boxes"]], q))
                                       for q in (0.05, 0.25, 0.5, 0.75, 0.95)},
             "near_duplicates_of_train": {s: len(v) for s, v in dup.items()},
             "train_identical_dhash_groups": train_dup_groups,
             "classes_final": NAMES, "dropped": sorted(DROP), "merged": MERGE}
    ensure_dir(REPORTS / "platform")
    (REPORTS / "platform/components_dataset_audit.json").write_text(json.dumps(audit, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: audit[k] for k in ("images", "image_sizes", "near_duplicates_of_train", "train_identical_dhash_groups",
                                            "box_side_px_quantiles")}, indent=1))
    print("objects (all splits):", dict(Counter(c for r in recs for c in r["cls"]).most_common()))

    # ---- YOLO export (val/test images that duplicate train are excluded)
    excluded = {(s, i) for s, v in dup.items() for i in v}
    cid = {n: i for i, n in enumerate(NAMES)}
    for s in FILES:
        ensure_dir(OUT / "images" / s)
        ensure_dir(OUT / "labels" / s)
    n_out = Counter()
    for r in recs:
        if (r["split"], r["image_id"]) in excluded:
            continue
        stem = f"{r['split']}_{r['image_id']:05d}"
        cv2.imwrite(str(OUT / "images" / r["split"] / f"{stem}.jpg"), r["img"], [cv2.IMWRITE_JPEG_QUALITY, 95])
        h, w = r["img"].shape[:2]
        lines = []
        for (x1, y1, x2, y2), c in zip(r["boxes"], r["cls"]):
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
            if x2 - x1 < 1 or y2 - y1 < 1:
                continue
            lines.append(f"{cid[c]} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
        (OUT / "labels" / r["split"] / f"{stem}.txt").write_text("\n".join(lines), encoding="utf-8")
        n_out[r["split"]] += 1
    yaml = "path: .\ntrain: images/train\nval: images/validation\ntest: images/test\nnames:\n" + \
           "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES))
    (OUT / "data.yaml").write_text(yaml, encoding="utf-8")
    (OUT / "README.txt").write_text(
        "RF100 printed-circuit-board (Roboflow 100, via Hugging Face Francesco/printed-circuit-board), CC BY 4.0 (RF100).\n"
        f"Exported by scripts/plat_10_components_data.py. Images: {dict(n_out)}. Excluded duplicates of train: "
        f"{ {s: len(v) for s, v in dup.items()} }.\n", encoding="utf-8")
    z = PROCESSED / "data_components.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_STORED) as zf:
        for p in OUT.rglob("*"):
            if p.is_file():
                zf.write(p, p.relative_to(OUT.parent))
    print("exported", dict(n_out), "->", z, f"{z.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
