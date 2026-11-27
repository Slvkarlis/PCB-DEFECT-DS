"""Label cleaning policy (applied after the automatic checks of `audit.label_checks`).

Policy (see JOURNAL D00x):
  degenerate      -> dropped (a side < 2 px carries no usable supervision)
  class_conflict  -> keep the first box, drop the later one(s) (two labels for one defect)
  duplicate       -> dropped
  out_of_bounds   -> clipped to the image
  huge / extreme_aspect -> KEPT but flagged (real "region" defects such as scratch areas or long
                     copper strips); they are reported separately in the error analysis.
Dropped boxes stay in the records with a "dropped:<reason>" flag (traceability), and are ignored
by `ImageRecord.kept_boxes()`.
"""
from __future__ import annotations

import numpy as np

from pcbdet.common.boxes import iou_matrix
from pcbdet.data.records import ImageRecord


def clean(records: list[ImageRecord], conflict_iou: float = 0.7) -> dict[str, int]:
    stats = {"dropped:degenerate": 0, "dropped:conflict": 0, "dropped:duplicate": 0, "clipped": 0}
    for r in records:
        for b in r.boxes:
            if "degenerate" in b.flags and "dropped:degenerate" not in b.flags:
                b.flags.append("dropped:degenerate")
                stats["dropped:degenerate"] += 1
            if "duplicate" in b.flags and "dropped:duplicate" not in b.flags:
                b.flags.append("dropped:duplicate")
                stats["dropped:duplicate"] += 1
            nx1, ny1 = max(0.0, b.x1), max(0.0, b.y1)
            nx2, ny2 = min(float(r.width), b.x2), min(float(r.height), b.y2)
            if (nx1, ny1, nx2, ny2) != (b.x1, b.y1, b.x2, b.y2):
                b.x1, b.y1, b.x2, b.y2 = nx1, ny1, nx2, ny2
                stats["clipped"] += 1
        kept = [b for b in r.boxes if not b.dropped]
        if len(kept) < 2:
            continue
        ious = iou_matrix(np.array([b.xyxy for b in kept]), np.array([b.xyxy for b in kept]))
        for i, b in enumerate(kept):
            if b.dropped:
                continue
            for j in range(i + 1, len(kept)):
                o = kept[j]
                if not o.dropped and o.cls != b.cls and ious[i, j] > conflict_iou:
                    o.flags.append("dropped:conflict")
                    stats["dropped:conflict"] += 1
    return stats
