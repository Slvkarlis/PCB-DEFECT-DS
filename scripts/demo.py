"""PCB defect detection demo (CPU, ONNX Runtime) on an image of ANY size.

Usage
  ./.venv/Scripts/python.exe -I scripts/demo.py path/to/board.jpg
  ./.venv/Scripts/python.exe -I scripts/demo.py board.jpg --scale 0.4          # known rescale factor
  ./.venv/Scripts/python.exe -I scripts/demo.py board.jpg --scale auto          # trace-width estimate
  ./.venv/Scripts/python.exe -I scripts/demo.py board.jpg --scale multi         # several scales merged
Options --model (default models/final/pcb_detector.onnx), --thresholds (per-class json), --out.
Writes <out>.jpg (boxes drawn) and <out>.json (boxes in original pixels, class, score).

The scale factor brings the board to the apparent size used in training (traces ~12 px wide,
defects ~30 px). Without it, a detector trained at one scale misses defects at another scale.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from pcbdet.common.paths import ROOT
from pcbdet.infer.autoscale import estimate_trace_width
from pcbdet.infer.backends import OnnxBackend
from pcbdet.infer.thresholds import apply_thresholds
from pcbdet.infer.tiled import TiledPredictor

COLORS = [(0, 0, 255), (0, 165, 255), (0, 255, 255), (0, 255, 0), (255, 255, 0), (255, 0, 0), (255, 0, 255),
          (128, 0, 255), (0, 128, 128), (128, 128, 0), (60, 60, 200)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--model", default=str(ROOT / "models/final/pcb_detector.onnx"))
    ap.add_argument("--meta", default=None, help="json with class names (default: <model>.json)")
    ap.add_argument("--thresholds", default=None, help="per-class thresholds json (default: <model>_thresholds.json)")
    ap.add_argument("--scale", default="auto", help="auto | multi | <float>")
    ap.add_argument("--conf", type=float, default=None, help="single global threshold (overrides per-class)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--threads", type=int, default=None)
    a = ap.parse_args()

    model = Path(a.model)
    meta = json.loads(Path(a.meta or model.with_suffix(".json")).read_text(encoding="utf-8"))
    names = meta["names"]
    th_path = Path(a.thresholds or str(model.with_suffix("")) + "_thresholds.json")
    th = json.loads(th_path.read_text(encoding="utf-8")) if th_path.exists() else {}
    img = cv2.imread(a.image, cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f"cannot read {a.image}")
    if a.scale == "auto":
        est = estimate_trace_width(img)
        factor = float(np.clip(est.factor, 0.1, 4.0)) if est.factor else 1.0
        how = f"auto (trace width {est.trace_px:.1f}px)" if est.factor else "auto failed -> 1.0"
    elif a.scale == "multi":
        factor = [0.25, 0.35, 0.5, 0.7, 1.0, 1.4]
        how = "multi-scale"
    else:
        factor = float(a.scale)
        how = "given"
    pred = TiledPredictor(OnnxBackend(model, intra_threads=a.threads), conf=0.01)
    t0 = time.time()
    det = pred(img, factor)
    dt = time.time() - t0
    keep = det.scores >= a.conf if a.conf is not None else apply_thresholds(det.scores, det.classes, names, th, default=0.25)
    det = det.filter(keep)
    vis = img.copy()
    th_line = max(2, int(max(img.shape[:2]) / 800))
    for b, s, c in zip(det.boxes, det.scores, det.classes):
        col = COLORS[int(c) % len(COLORS)]
        x1, y1, x2, y2 = (int(v) for v in b)
        cv2.rectangle(vis, (x1, y1), (x2, y2), col, th_line)
        cv2.putText(vis, f"{names[int(c)]} {s:.2f}", (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.4 * th_line, col, th_line)
    out = Path(a.out or Path(a.image).with_name(Path(a.image).stem + "_pred"))
    cv2.imwrite(str(out.with_suffix(".jpg")), vis)
    res = {"image": a.image, "size": [img.shape[1], img.shape[0]], "scale": factor, "scale_mode": how,
           "tiles": pred.last_n_tiles, "seconds": round(dt, 2),
           "detections": [{"box": [round(float(v), 1) for v in b], "class": names[int(c)], "score": round(float(s), 3)}
                          for b, s, c in zip(det.boxes, det.scores, det.classes)]}
    out.with_suffix(".json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"{len(det)} defects | scale {how} = {factor} | {pred.last_n_tiles} tiles | {dt:.2f} s | -> {out.with_suffix('.jpg')}")


if __name__ == "__main__":
    main()
