"""Step 7 (Part 1): export the final detector to ONNX, verify it, time it on CPU, and package it.

1. Ultralytics export (640x640, batch 1, fp32, simplified graph)
2. Parity check: tiled inference with the ONNX backend vs the PyTorch backend on validation images
   (same pipeline, same scale factors) -> class-agnostic AP must match closely
3. CPU timing (ONNX Runtime): ms per 640 tile and seconds per board for each source
4. Per-class thresholds for a target recall on the validation split (IoU 0.1 = defect found)
5. Package: models/final/pcb_detector.onnx + .json (class names, scale info) + _thresholds.json
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import time

import cv2
import numpy as np
import onnxruntime as ort

from pcbdet.common.paths import EXPERIMENTS, ROOT, ensure_dir
from pcbdet.data.taxonomy import Taxonomy
from pcbdet.eval.detection import average_precision, build_table
from pcbdet.eval.runner import image_evals, load_split, predict_records, training_factors
from pcbdet.infer.backends import OnnxBackend, UltralyticsBackend
from pcbdet.infer.thresholds import per_class_thresholds
from pcbdet.infer.tiled import TiledPredictor


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--target-recall", type=float, default=0.9)
    ap.add_argument("--n-parity", type=int, default=120)
    a = ap.parse_args()
    exp = sorted(EXPERIMENTS.glob(f"{a.exp}_*"))[0]
    pt = exp / "train" / "weights" / "best.pt"
    from ultralytics import YOLO

    onnx_path = YOLO(str(pt)).export(format="onnx", imgsz=640, batch=1, dynamic=False, simplify=True, half=False)
    onnx_path = str(onnx_path)
    print("exported", onnx_path)
    tax = Taxonomy.load()
    tf = training_factors()
    fn = lambda r: tf.get(r.source, 1.0)

    # ---- parity on a random subset of validation images
    recs = load_split("val", ["dspcbsd", "pku", "deeppcb"])
    rng = random.Random(0)
    sub = rng.sample(recs, min(a.n_parity, len(recs)))
    p_onnx = TiledPredictor(OnnxBackend(onnx_path))
    p_torch = TiledPredictor(UltralyticsBackend(pt))
    res = {}
    for name, p in (("onnx", p_onnx), ("torch", p_torch)):
        preds = predict_records(p, sub, fn, cache=None, log_every=0)
        t = build_table(image_evals(sub, preds, fn), None, class_agnostic=True)
        ap_ = average_precision(t)
        res[name] = {"agn_AP50": float(ap_[1]), "agn_AP10": float(ap_[0])}
    print("parity:", res)

    # ---- CPU timing with ONNX Runtime
    timing = {}
    so_threads = None
    p_cpu = TiledPredictor(OnnxBackend(onnx_path, intra_threads=so_threads))
    for src in ("dspcbsd", "pku", "deeppcb"):
        rs = [r for r in recs if r.source == src][:5]
        tiles, secs = 0, 0.0
        for r in rs:
            img = cv2.imread(str(r.abspath))
            t0 = time.time()
            p_cpu(img, fn(r))
            secs += time.time() - t0
            tiles += p_cpu.last_n_tiles
        timing[src] = {"s_per_image": round(secs / len(rs), 3), "ms_per_tile": round(1000 * secs / max(tiles, 1), 1),
                       "tiles_per_image": round(tiles / len(rs), 1)}
    timing["cpu"] = ort.get_device()
    print("CPU timing:", timing)

    # ---- per-class thresholds on the FULL validation split (cached torch predictions of the experiment)
    preds = predict_records(TiledPredictor(UltralyticsBackend(pt)), recs, fn, cache=exp / "preds" / "val_tiled_mr0.8_dspcbsd-pku-deeppcb.jsonl")
    ims = image_evals(recs, preds, fn)
    th = per_class_thresholds(ims, tax.classes, tax.classes, target=a.target_recall, iou_index=0)
    print(json.dumps(th, indent=1))

    # ---- package
    out = ensure_dir(ROOT / "models" / "final")
    dst = out / "pcb_detector.onnx"
    shutil.copy(onnx_path, dst)
    meta = {"names": tax.classes, "source_experiment": exp.name, "input": "640x640 BGR->RGB /255",
            "training_scale_factors": tf, "target_trace_width_px": 12.0, "parity": res, "cpu_timing": timing}
    (out / "pcb_detector.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    (out / "pcb_detector_thresholds.json").write_text(json.dumps(th, indent=1), encoding="utf-8")
    (exp / "export_report.json").write_text(json.dumps(meta | {"thresholds": th}, indent=1), encoding="utf-8")
    print("packaged in", out)


if __name__ == "__main__":
    main()
