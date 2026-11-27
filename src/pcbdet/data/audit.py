"""Dataset audit: tables of images/boxes, size statistics, automatic label-quality checks.

Everything works on unified ImageRecord lists, so the same audit runs on every source
(Part 1 bare PCBs and Part 2 PCBA datasets).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from pcbdet.common.boxes import iou_matrix
from pcbdet.data.records import ImageRecord

# COCO size buckets on box AREA (pixels^2)
COCO_SMALL = 32 ** 2
COCO_MEDIUM = 96 ** 2


def coco_bucket(area_px: float) -> str:
    if area_px < COCO_SMALL:
        return "small"
    if area_px < COCO_MEDIUM:
        return "medium"
    return "large"


def frames(records: list[ImageRecord], kept_only: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-image and per-box DataFrames."""
    img_rows, box_rows = [], []
    for r in records:
        bs = r.kept_boxes() if kept_only else r.boxes
        img_rows.append(
            dict(image_id=r.image_id, source=r.source, group=r.group, split=r.split, width=r.width,
                 height=r.height, n_boxes=len(bs), px_per_mm=r.px_per_mm,
                 template=bool(r.meta.get("template", False)), prefix=r.meta.get("prefix"),
                 orig_split=r.meta.get("orig_split"))
        )
        for k, b in enumerate(bs):
            w, h = b.w, b.h
            a = max(w, 0) * max(h, 0)
            box_rows.append(
                dict(image_id=r.image_id, source=r.source, group=r.group, split=r.split, k=k, cls=b.cls,
                     src_cls=b.src_cls, x1=b.x1, y1=b.y1, x2=b.x2, y2=b.y2, w=w, h=h, area=a,
                     sqrt_area=np.sqrt(a), aspect=max(w, 1e-6) / max(h, 1e-6),
                     area_frac=a / (r.width * r.height), bucket=coco_bucket(a), px_per_mm=r.px_per_mm,
                     size_mm=(np.sqrt(a) / r.px_per_mm) if r.px_per_mm else np.nan,
                     flags="|".join(b.flags), prefix=r.meta.get("prefix"))
            )
    return pd.DataFrame(img_rows), pd.DataFrame(box_rows)


def label_checks(records: list[ImageRecord], dup_iou: float = 0.9, conflict_iou: float = 0.7,
                 huge_frac: float = 0.5, aspect_max: float = 12.0, min_side: float = 2.0) -> pd.DataFrame:
    """Flag suspicious boxes IN PLACE (Box.flags) and return a table of all flags.

    Flags (not drops: the cleaning stage decides what to do with them):
      degenerate      side < min_side px
      out_of_bounds   box exceeds the image by > 1 px
      duplicate       same class, IoU > dup_iou with an earlier box of the same image
      class_conflict  different class, IoU > conflict_iou (two labels for one defect)
      huge            box covers > huge_frac of the image
      extreme_aspect  elongation > aspect_max
    """
    rows = []
    for r in records:
        bs = r.boxes
        if not bs:
            continue
        arr = np.array([b.xyxy for b in bs], float)
        ious = iou_matrix(arr, arr)
        for i, b in enumerate(bs):
            fl = []
            if b.w < min_side or b.h < min_side:
                fl.append("degenerate")
            if b.x1 < -1 or b.y1 < -1 or b.x2 > r.width + 1 or b.y2 > r.height + 1:
                fl.append("out_of_bounds")
            for j in range(i):
                if ious[i, j] > dup_iou and bs[j].cls == b.cls:
                    fl.append("duplicate")
                    break
            for j in range(len(bs)):
                if j != i and ious[i, j] > conflict_iou and bs[j].cls != b.cls:
                    fl.append("class_conflict")
                    break
            if (b.w * b.h) / (r.width * r.height) > huge_frac:
                fl.append("huge")
            if max(b.w, 1e-6) / max(b.h, 1e-6) > aspect_max or max(b.h, 1e-6) / max(b.w, 1e-6) > aspect_max:
                fl.append("extreme_aspect")
            for f in fl:
                if f not in b.flags:
                    b.flags.append(f)
                rows.append(dict(image_id=r.image_id, source=r.source, k=i, cls=b.cls, flag=f))
    return pd.DataFrame(rows, columns=["image_id", "source", "k", "cls", "flag"])


def class_table(boxes: pd.DataFrame) -> pd.DataFrame:
    t = boxes.pivot_table(index="src_cls", columns="source", values="k", aggfunc="count", fill_value=0)
    return t


def size_table(boxes: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    g = boxes.groupby(by)
    out = pd.DataFrame({
        "n": g.size(),
        "sqrtA_p05": g.sqrt_area.quantile(0.05),
        "sqrtA_p50": g.sqrt_area.median(),
        "sqrtA_p95": g.sqrt_area.quantile(0.95),
        "minside_p05": g.apply(lambda d: np.minimum(d.w, d.h).quantile(0.05), include_groups=False),
        "small%": g.bucket.apply(lambda s: 100 * (s == "small").mean()),
        "medium%": g.bucket.apply(lambda s: 100 * (s == "medium").mean()),
        "large%": g.bucket.apply(lambda s: 100 * (s == "large").mean()),
        "size_mm_p50": g.size_mm.median(),
    })
    return out.round(2)


def imbalance_ratio(counts: pd.Series) -> float:
    c = counts[counts > 0]
    return float(c.max() / c.min()) if len(c) else float("nan")
