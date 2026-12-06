"""Evaluate a trained experiment on ORIGINAL full images (not tiles), with the full breakdown.

Examples
  # tiled pipeline, each source at its training scale factor (known calibration), validation split
  ./.venv/Scripts/python.exe -I scripts/p1_05_evaluate.py --exp E001 --split val
  # first-attempt style: whole image letterboxed to imgsz
  ./.venv/Scripts/python.exe -I scripts/p1_05_evaluate.py --exp E000 --split test --sources pku --mode whole --imgsz 640
Outputs: results/experiments/<exp>/eval/<tag>.csv  (+ headline printed), cached predictions in preds/.
"""
from __future__ import annotations

import argparse
import json

from pcbdet.common.paths import EXPERIMENTS
from pcbdet.eval.runner import headline, image_evals, load_split, predict_records, score, training_factors
from pcbdet.infer.backends import UltralyticsBackend
from pcbdet.infer.tiled import TiledPredictor, WholeImagePredictor


def find_exp(exp_id: str):
    c = sorted(EXPERIMENTS.glob(f"{exp_id}_*"))
    if not c:
        raise FileNotFoundError(exp_id)
    return c[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--sources", default="dspcbsd,pku,deeppcb")
    ap.add_argument("--mode", default="tiled", choices=["tiled", "whole"])
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--scale-mult", type=float, default=1.0, help="multiply the training factor (scale sensitivity)")
    ap.add_argument("--merge", default="nmm", choices=["nmm", "nms", "none"])
    ap.add_argument("--merge-ratio", type=float, default=0.8, help="NMM min score ratio (0 = old rule, D016)")
    ap.add_argument("--conf-op", type=float, default=0.25)
    ap.add_argument("--weights", default="best.pt")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    exp = find_exp(a.exp)
    w = exp / "train" / "weights" / a.weights
    sources = a.sources.split(",")
    recs = load_split(a.split, sources)
    tf = training_factors()
    if a.mode == "tiled":
        pred = TiledPredictor(UltralyticsBackend(w), merge_mode=a.merge, merge_min_ratio=a.merge_ratio)
        factor_fn = lambda r: tf.get(r.source, 1.0) * a.scale_mult
    else:
        pred = WholeImagePredictor(w, imgsz=a.imgsz)
        factor_fn = lambda r: 1.0
    tag = a.tag or f"{a.split}_{a.mode}" + (f"_imgsz{a.imgsz}" if a.mode == "whole" else "") + \
        (f"_x{a.scale_mult:g}" if a.scale_mult != 1 else "") + (f"_{a.merge}" if a.merge != "nmm" else "") +         (f"_mr{a.merge_ratio:g}" if a.mode == "tiled" and a.merge == "nmm" and a.merge_ratio > 0 else "")
    preds = predict_records(pred, recs, factor_fn, cache=exp / "preds" / f"{tag}_{'-'.join(sources)}.jsonl", force=a.force)
    ims = image_evals(recs, preds, factor_fn)
    df = score(ims, a.conf_op, tag={"exp": a.exp, "eval": tag})
    out = exp / "eval"
    out.mkdir(exist_ok=True)
    df.to_csv(out / f"{tag}_{'-'.join(sources)}.csv", index=False)
    h = headline(df)
    h.to_csv(out / f"{tag}_{'-'.join(sources)}_headline.csv", index=False)
    print(h.round(4).to_string(index=False))
    print(json.dumps({"exp": a.exp, "eval": tag, "n_images": len(recs)}))


if __name__ == "__main__":
    main()
