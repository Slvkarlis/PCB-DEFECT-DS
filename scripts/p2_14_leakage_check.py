"""Part 2: leakage control for the open solder-joint experiments (E111 spots, E112 joint classification).

Question: are there test/val images that are (near-)copies of a training image? If so, the very high
validation scores (E111 mAP50 0.99, E112 top-1 0.996) may be inflated.
Method: exact copies (MD5 of the pixels) and perceptual-hash near-duplicates (Hamming <= 4 and == 0)
between splits. Over-sampled training copies are counted once.
Output: reports/partie2/leakage_solder.json
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from pcbdet.common.paths import PROCESSED, REPORTS, ensure_dir
from pcbdet.data.leakage import phash_many


def md5_pixels(p: str) -> str:
    im = cv2.imread(p, cv2.IMREAD_COLOR)
    return hashlib.md5(im.tobytes() + str(im.shape).encode()).hexdigest()


def cross(paths: dict[str, list[str]], ref: str = "train") -> dict:
    allp = [p for s in paths for p in paths[s]]
    split = [s for s in paths for _ in paths[s]]
    md5 = [md5_pixels(p) for p in allp]
    h = np.packbits(phash_many(allp), axis=1)
    lut = np.array([bin(i).count("1") for i in range(256)], np.uint8)
    split = np.array(split)
    tr = np.where(split == ref)[0]
    tr_md5 = {md5[i] for i in tr}
    out = {"n": {s: len(v) for s, v in paths.items()}}
    for s in paths:
        if s == ref:
            continue
        idx = np.where(split == s)[0]
        d = lut[h[idx][:, None, :] ^ h[tr][None, :, :]].sum(-1).min(1) if len(tr) and len(idx) else np.zeros(0)
        out[s] = {"exact_copy_of_train": int(sum(md5[i] in tr_md5 for i in idx)),
                  "phash_dist0": int((d == 0).sum()), "phash_le4": int((d <= 4).sum()),
                  "share_le4": round(float((d <= 4).mean()), 4) if len(d) else None}
    return out


def main() -> None:
    res = {}
    # E112: ImageFolder crops; over-sampled copies in train share the source stem
    root = PROCESSED / "p2_solder_cls"
    paths = {}
    for s in ("train", "val", "test"):
        files = sorted(str(p) for p in (root / s).glob("*/*") if p.suffix.lower() in (".jpg", ".png", ".jpeg", ".bmp", ".tif", ".tiff"))
        seen, uniq = set(), []
        for f in files:
            k = Path(f).parent.name + "/" + Path(f).stem.split("_dup")[0]
            if k not in seen:
                seen.add(k)
                uniq.append(f)
        paths[s] = uniq
    res["E112_solder_cls"] = cross(paths)
    # E111: spots detection lists
    sp = PROCESSED / "p2_spots"
    paths = {s: [str((sp / l).resolve()) for l in (sp / f"list_{s}.txt").read_text(encoding="utf-8").split()]
             for s in ("train", "val", "test")}
    res["E111_spots"] = cross(paths)
    out = ensure_dir(REPORTS / "partie2")
    (out / "leakage_solder.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
