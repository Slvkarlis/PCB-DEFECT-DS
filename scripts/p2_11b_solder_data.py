"""Part 2, step 11c: open solder-joint datasets (no licence stated -> research use only, not redistributed).

E111 data: hugh-98/spotsDatasets — AOI images (416/832/1024 px) with VOC boxes of solder joints
           (single class "spot"). File name = capture timestamp + "PCB<n>": the timestamp identifies
           one capture session (one board) -> grouped split by timestamp (no leakage between boards).
E112 data: furkanulger/solder-joint-dataset — 17-60 px crops of single joints, 5 classes
           (normal, excessive_solder, insufficient_solder, shifted_component, short).
           Stratified split 70/15/15; minority classes over-sampled in TRAIN only.
Outputs: data/processed/p2_spots/ (YOLO detect) and data/processed/p2_solder_cls/ (ImageFolder).
"""
from __future__ import annotations

import collections
import random
import re
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

from pcbdet.common.paths import PROCESSED, RAW, ensure_dir
from pcbdet.data.export_yolo import write_list


def spots() -> None:
    out = PROCESSED / "p2_spots"
    if out.exists():
        shutil.rmtree(out)
    xmls = sorted(RAW.glob("gh_hugh-98_spotsDatasets/*/*/Annotations/*.xml"))
    items = []
    for x in xmls:
        img = x.parent.parent / "JPEGImages" / (x.stem + ".jpg")
        if not img.exists():
            continue
        m = re.match(r"(\d{17})", x.stem)
        group = f"{x.parent.parent.name}_{m.group(1) if m else x.stem}"
        items.append((x, img, group))
    groups = sorted({g for _, _, g in items})
    rng = random.Random(42)
    rng.shuffle(groups)
    n = len(groups)
    split_of = {g: ("test" if i < max(1, round(0.15 * n)) else "val" if i < max(2, round(0.30 * n)) else "train") for i, g in enumerate(groups)}
    lists = collections.defaultdict(list)
    for x, img, g in items:
        s = split_of[g]
        r = ET.parse(x).getroot()
        W, H = int(r.find("size/width").text), int(r.find("size/height").text)
        lines = []
        for o in r.findall("object"):
            b = o.find("bndbox")
            x1, y1, x2, y2 = (float(b.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax"))
            lines.append(f"0 {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
        stem = f"{g}__{x.stem}"
        dst = ensure_dir(out / "images" / s) / f"{stem}.jpg"
        shutil.copy(img, dst)
        (ensure_dir(out / "labels" / s) / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        lists[s].append(f"./images/{s}/{stem}.jpg")
    for s, v in lists.items():
        write_list(sorted(v), out, s)
    print("spots: groups", n, {s: len(v) for s, v in lists.items()},
          "groups per split", collections.Counter(split_of.values()))


def solder_cls() -> None:
    out = PROCESSED / "p2_solder_cls"
    if out.exists():
        shutil.rmtree(out)
    base = next(RAW.glob("gh_furkanulger_solder-joint-dataset/*"))
    rng = random.Random(42)
    counts = {}
    for cdir in sorted(p for p in base.iterdir() if p.is_dir()):
        files = sorted(cdir.glob("*.*"))
        rng.shuffle(files)
        n = len(files)
        n_te, n_va = round(0.15 * n), round(0.15 * n)
        parts = {"test": files[:n_te], "val": files[n_te:n_te + n_va], "train": files[n_te + n_va:]}
        for s, fs in parts.items():
            d = ensure_dir(out / s / cdir.name)
            for f in fs:
                shutil.copy(f, d / (f.stem.replace(" ", "_") + "_" + f.suffix[1:].lower() + f.suffix.lower()))
        counts[cdir.name] = {s: len(v) for s, v in parts.items()}
    # over-sample minority classes in TRAIN only (copies), up to 40 % of the majority class
    tr = out / "train"
    sizes = {c.name: len(list(c.glob("*.*"))) for c in tr.iterdir()}
    target = int(0.4 * max(sizes.values()))
    for c, k in sizes.items():
        files = sorted((tr / c).glob("*.*"))
        i = 0
        while k < target:
            src = files[i % len(files)]
            shutil.copy(src, tr / c / f"{src.stem}_dup{i}{src.suffix}")
            k += 1
            i += 1
    print("solder cls split (before oversampling):", counts)
    print("train after oversampling:", {c.name: len(list(c.glob("*.*"))) for c in tr.iterdir()})


if __name__ == "__main__":
    spots()
    solder_cls()
