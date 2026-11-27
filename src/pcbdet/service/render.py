"""Annotated image (defects + components drawn on the photo), shared by the PDF report and the API."""
from __future__ import annotations

import cv2
import numpy as np

SEV_COLOR = {"critique": (40, 40, 230), "majeur": (0, 150, 255), "mineur": (0, 210, 230)}  # BGR
COMP_COLOR = (230, 160, 40)


def annotate(img: np.ndarray, result: dict, max_side: int = 1800, components: bool = True) -> np.ndarray:
    h, w = img.shape[:2]
    s = min(1.0, max_side / max(h, w))
    vis = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else img.copy()
    t = max(2, int(max(vis.shape[:2]) / 600))
    fs = 0.45 * t
    mods = result.get("modules", {})
    if components:
        for it in mods.get("components", {}).get("items", []):
            x1, y1, x2, y2 = (int(v * s) for v in it["box"])
            cv2.rectangle(vis, (x1, y1), (x2, y2), COMP_COLOR, max(1, t - 1))
    for f in mods.get("defects", {}).get("findings", []):
        x1, y1, x2, y2 = (int(v * s) for v in f["box"])
        pad = 3 * t
        col = SEV_COLOR.get(f["severity"], (0, 0, 255))
        cv2.rectangle(vis, (x1 - pad, y1 - pad), (x2 + pad, y2 + pad), col, t)
        lab = f"{f['id']}"
        (tw, th), _ = cv2.getTextSize(lab, cv2.FONT_HERSHEY_SIMPLEX, fs, t)
        cv2.rectangle(vis, (x1 - pad, y1 - pad - th - 6), (x1 - pad + tw + 6, y1 - pad), col, -1)
        cv2.putText(vis, lab, (x1 - pad + 3, y1 - pad - 4), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), t)
    return vis
