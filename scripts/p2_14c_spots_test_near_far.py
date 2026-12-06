"""Part 2: E111 (solder-joint localisation) on its TEST split, split into images that have a
near-identical training view (pHash Hamming <= 4: same board region captured again) and the others.
The grouped split (by capture timestamp) keeps boards apart but not board DESIGNS, so the "near" part
measures a known product, the "far" part comes closer to an unseen one. CPU, Ultralytics val.
Output: results/partie2/E111_test_near_far.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import yaml

from pcbdet.common.paths import EXPERIMENTS, PROCESSED, REPORTS
from pcbdet.data.leakage import phash_many


def main() -> None:
    from ultralytics import YOLO

    sp = PROCESSED / "p2_spots"
    P = {s: [str((sp / l).resolve()).replace("\\", "/") for l in (sp / f"list_{s}.txt").read_text(encoding="utf-8").split()]
         for s in ("train", "test")}
    lut = np.array([bin(i).count("1") for i in range(256)], np.uint8)
    ht, hs = (np.packbits(phash_many(P[s]), axis=1) for s in ("train", "test"))
    d = lut[hs[:, None, :] ^ ht[None, :, :]].sum(-1).min(1)
    exp = sorted(EXPERIMENTS.glob("E111_*"))[0]
    m = YOLO(str(exp / "train" / "weights" / "best.pt"))
    names = yaml.safe_load((exp / "data.yaml").read_text(encoding="utf-8"))["names"]
    rows = []
    for name, keep in (("tout", np.ones(len(d), bool)), ("proche (dist<=4)", d <= 4), ("eloigne (dist>4)", d > 4)):
        lst = sp / f"list_test_{name.split()[0]}.txt"
        lst.write_text("\n".join(np.array(P["test"])[keep]) + "\n", encoding="utf-8")
        y = sp / f"data_test_{name.split()[0]}.yaml"
        y.write_text(yaml.safe_dump({"path": str(sp).replace("\\", "/"), "train": str(lst).replace("\\", "/"),
                                     "val": str(lst).replace("\\", "/"), "names": names}), encoding="utf-8")
        r = m.val(data=str(y), imgsz=640, device="cpu", batch=8, plots=False, verbose=False, project=str(exp / "eval_tmp"), name=name.split()[0], exist_ok=True)
        rows.append(dict(subset=name, n_images=int(keep.sum()), mAP50=r.box.map50, mAP50_95=r.box.map, precision=r.box.mp, recall=r.box.mr))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(REPORTS / "partie2" / "E111_test_near_far.csv", index=False)


if __name__ == "__main__":
    main()
