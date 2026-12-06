"""Part 2: E112 (solder-joint classification) on its TEST split, with and without the crops that are
exact pixel copies of a training crop (found by p2_14_leakage_check.py). CPU inference.
Output: results/partie2/E112_test_dedup.csv
"""
from __future__ import annotations

import hashlib

import cv2
import pandas as pd

from pcbdet.common.paths import EXPERIMENTS, PROCESSED, REPORTS

EXTS = (".jpg", ".png", ".jpeg", ".bmp", ".tif", ".tiff")


def md5(p) -> str:
    im = cv2.imread(str(p), cv2.IMREAD_COLOR)
    return hashlib.md5(im.tobytes() + str(im.shape).encode()).hexdigest()


def main() -> None:
    from ultralytics import YOLO

    root = PROCESSED / "p2_solder_cls"
    train_md5 = {md5(p) for p in (root / "train").glob("*/*") if p.suffix.lower() in EXTS}
    m = YOLO(str(sorted(EXPERIMENTS.glob("E112_*"))[0] / "train" / "weights" / "best.pt"))
    rows = []
    for split in ("val", "test"):
        files = [p for p in sorted((root / split).glob("*/*")) if p.suffix.lower() in EXTS]
        res = m.predict([str(p) for p in files], imgsz=64, device="cpu", verbose=False, batch=64)
        for p, r in zip(files, res):
            rows.append(dict(split=split, true=p.parent.name, pred=r.names[int(r.probs.top1)], copy_of_train=md5(p) in train_md5))
    d = pd.DataFrame(rows)
    d["ok"] = d.true == d.pred
    out = []
    for split, g in d.groupby("split"):
        for name, sub in (("tout", g), ("sans copies", g[~g.copy_of_train])):
            rec = sub.groupby("true").ok.mean()
            out.append(dict(split=split, subset=name, n=len(sub), accuracy=sub.ok.mean(),
                            balanced_accuracy=rec.mean(), **{f"recall_{k}": v for k, v in rec.items()},
                            **{f"n_{k}": int(v) for k, v in sub.true.value_counts().items()}))
    o = pd.DataFrame(out)
    o.to_csv(REPORTS / "partie2" / "E112_test_dedup.csv", index=False)
    pd.set_option("display.width", 250)
    print(o.round(3).T.to_string())
    print(d[d.copy_of_train].true.value_counts())


if __name__ == "__main__":
    main()
