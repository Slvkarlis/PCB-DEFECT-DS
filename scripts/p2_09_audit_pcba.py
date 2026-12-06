"""Part 2, step 9: audit of the PCBA data (VisA pcb1-4 + open solder-joint sets).

VisA: image sizes, normal/anomalous counts per split, anomaly types, defect area fraction, number of
connected regions per anomalous image, region size in px. Solder sets: box/crop sizes, classes.
Output: results/partie2/audit_pcba.json + figures (examples of every anomaly type).
"""
from __future__ import annotations

import collections
import json
import random

import cv2
import numpy as np

from pcbdet.common.paths import FIGURES, INTERIM, PROCESSED, REPORTS, ROOT, ensure_dir
from pcbdet.data.records import load_records
from pcbdet.viz.sheets import grid


def main() -> None:
    out = ensure_dir(REPORTS / "partie2")
    recs = load_records(INTERIM / "records_visa.jsonl")
    res = {"visa": {}}
    example_tiles = []
    rng = random.Random(0)
    for cat in ["pcb1", "pcb2", "pcb3", "pcb4"]:
        rs = [r for r in recs if r.meta["category"] == cat]
        an = [r for r in rs if r.meta["label"] == "anomaly"]
        fr, nreg, rsz = [], [], []
        for r in an:
            m = cv2.imread(str(ROOT / r.meta["mask"]), cv2.IMREAD_GRAYSCALE) > 0
            fr.append(m.mean())
            n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
            nreg.append(n - 1)
            rsz += [float(np.sqrt(a)) for a in st[1:, cv2.CC_STAT_AREA]]
        types = collections.Counter(t for r in an for t in r.meta["types"])
        sizes = collections.Counter((r.width, r.height) for r in rs)
        res["visa"][cat] = {
            "images": len(rs), "train_normal": sum(1 for r in rs if r.split == "train"),
            "test_normal": sum(1 for r in rs if r.split != "train" and r.meta["label"] == "normal"), "test_anomalous": len(an),
            "image_sizes": {f"{w}x{h}": n for (w, h), n in sizes.most_common(3)},
            "types": dict(types), "defect_area_pct_median": round(100 * float(np.median(fr)), 3),
            "defect_area_pct_p10_p90": [round(100 * float(np.percentile(fr, q)), 3) for q in (10, 90)],
            "regions_per_image_mean": round(float(np.mean(nreg)), 2),
            "region_size_px_median": round(float(np.median(rsz)), 1), "region_size_px_p10": round(float(np.percentile(rsz, 10)), 1)}
        # one example per type with its mask contour
        for t in sorted(types):
            cand = [r for r in an if t in r.meta["types"]]
            r = rng.choice(cand)
            img = cv2.imread(str(r.abspath))
            m = (cv2.imread(str(ROOT / r.meta["mask"]), cv2.IMREAD_GRAYSCALE) > 0).astype(np.uint8)
            x, y, w, h = cv2.boundingRect(m)
            cx, cy = x + w // 2, y + h // 2
            s = max(w, h, 60) * 2
            x0, y0 = max(0, cx - s // 2), max(0, cy - s // 2)
            crop = img[y0:y0 + s, x0:x0 + s].copy()
            cs, _ = cv2.findContours(m[y0:y0 + s, x0:x0 + s], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(crop, cs, -1, (0, 0, 255), 2)
            crop = cv2.resize(crop, (200, 200))
            cv2.putText(crop, f"{cat}:{t}"[:24], (3, 195), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
            example_tiles.append(crop)
        # one full normal image per category
        r = next(r for r in rs if r.meta["label"] == "normal")
        cv2.imwrite(str(ensure_dir(FIGURES) / f"p2_visa_{cat}_normal.jpg"), cv2.resize(cv2.imread(str(r.abspath)), None, fx=0.5, fy=0.5))
    cv2.imwrite(str(FIGURES / "p2_visa_anomaly_types.jpg"), grid(example_tiles, 6, "VisA pcb1-4: one example per anomaly type (red = mask)"))
    # solder sets
    spots = [l for f in (PROCESSED / "p2_spots" / "labels").rglob("*.txt") for l in f.read_text().splitlines() if l.strip()]
    res["spots"] = {"images": sum(1 for _ in (PROCESSED / "p2_spots" / "images").rglob("*.jpg")), "boxes": len(spots)}
    cls_dir = PROCESSED / "p2_solder_cls"
    res["solder_cls"] = {s: {c.name: len(list(c.glob("*.*"))) for c in (cls_dir / s).iterdir()} for s in ("train", "val", "test")}
    (out / "audit_pcba.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
