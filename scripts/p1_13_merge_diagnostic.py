"""Diagnostic (Part 1): is the cross-tile MERGE step responsible for the giant boxes?

Hypothesis (P005): greedy NMM with intersection-over-smaller is run on ALL raw boxes down to
conf 0.001. A confident small box lying inside a large near-zero-confidence box has IoS = 1 with it,
so the union (= the large box) replaces the good box while keeping the good score. In-domain the
model emits few large boxes, so the damage is small; out of domain it emits many -> giant boxes.

Method: run the tiled predictor ONCE with merging disabled (raw tile boxes, cached), then apply each
merge rule offline and score with the same evaluator.
Usage: p1_13_merge_diagnostic.py --exp E004 --split test --sources pcbdefect --factor calibrated
       p1_13_merge_diagnostic.py --exp E004 --split val  --sources dspcbsd,pku,deeppcb
Output: results/partie1/merge_diagnostic/<exp>_<split>_<sources>_<factor>.csv
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from pcbdet.common.paths import EXPERIMENTS, REPORTS, ensure_dir
from pcbdet.data.taxonomy import Taxonomy
from pcbdet.eval.detection import build_table, recall_at
from pcbdet.eval.runner import UNKNOWN_CLASS, headline, image_evals, load_split, predict_records, score, training_factors
from pcbdet.infer.backends import UltralyticsBackend
from pcbdet.infer.merge import greedy_merge
from pcbdet.infer.tiled import Detections, TiledPredictor

VARIANTS = {  # name: (mode, metric, thr, min_ratio)
    "nmm_ios (actuel)": ("nmm", "ios", 0.5, 0.0),
    "nmm_ios_ratio0.5": ("nmm", "ios", 0.5, 0.5),
    "nmm_ios_ratio0.8": ("nmm", "ios", 0.5, 0.8),
    "nms_ios": ("nms", "ios", 0.5, 0.0),
    "nms_iou": ("nms", "iou", 0.5, 0.0),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--sources", default="dspcbsd,pku,deeppcb")
    ap.add_argument("--factor", default="training", help="training | calibrated | oracle (PCB-Defect)")
    ap.add_argument("--images", default=None, help="optional json list of image ids to keep")
    ap.add_argument("--conf-op", type=float, default=0.25)
    a = ap.parse_args()
    exp = sorted(EXPERIMENTS.glob(f"{a.exp}_*"))[0]
    sources = a.sources.split(",")
    recs = load_split(a.split, sources)
    if a.images:
        keep = set(json.loads(open(a.images, encoding="utf-8").read()))
        recs = [r for r in recs if r.image_id in keep]
    if a.factor == "training":
        tf = training_factors()
        fn = lambda r: tf.get(r.source, 1.0)
    elif a.factor == "calibrated":
        af = json.loads((EXPERIMENTS / "pcbdefect_auto_factors.json").read_text(encoding="utf-8"))
        calib = float(np.nanmedian(list(af.values())))
        fn = lambda r: calib
    elif a.factor == "oracle":
        def fn(r):
            b = r.boxes_array()
            return float(np.clip(30.0 / np.median(np.sqrt((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]))), 0.1, 4))
    else:
        fn = lambda r: float(a.factor)
    pred = TiledPredictor(UltralyticsBackend(exp / "train" / "weights" / "best.pt"), merge_mode="none")
    tag = f"raw_{a.split}_{'-'.join(sources)}_{a.factor}"
    raw = predict_records(pred, recs, fn, cache=exp / "preds" / f"{tag}.jsonl", log_every=50)
    tax = Taxonomy.load()
    classes = tax.shared if "pcbdefect" in sources else None
    rows = []
    for name, (mode, metric, thr, ratio) in VARIANTS.items():
        merged = {}
        for k, d in raw.items():
            b, s, c = greedy_merge(d.boxes, d.scores, d.classes, thr, metric, mode, min_ratio=ratio)
            merged[k] = Detections(b, s, c)
        ims = image_evals(recs, merged, fn)
        df = score(ims, a.conf_op, tag={"exp": a.exp, "merge": name}, classes=classes)
        h = headline(df)
        ag = df[(df.scope == "agnostic") & (df["size"] == "all")].set_index("source")
        h["agn_R10_op"] = h.source.map(ag.R10_op)
        # median size ratio (pred / GT side) of the confident boxes, to see "giant boxes" directly
        side_p = np.concatenate([np.sqrt(np.prod(np.diff(m.boxes.reshape(-1, 2, 2), axis=1)[:, 0], 1))[m.scores >= a.conf_op]
                                 for m in merged.values()] or [np.zeros(0)])
        side_g = np.concatenate([np.sqrt((r.boxes_array()[:, 2] - r.boxes_array()[:, 0]) * (r.boxes_array()[:, 3] - r.boxes_array()[:, 1]))
                                 for r in recs] or [np.zeros(0)])
        h["median_pred_side_px"] = float(np.median(side_p)) if len(side_p) else np.nan
        h["median_gt_side_px"] = float(np.median(side_g)) if len(side_g) else np.nan
        if "pcbdefect" in sources:
            sub = [type(im)(im.image_id, im.source, im.gt_boxes[im.gt_cls == UNKNOWN_CLASS], np.zeros((im.gt_cls == UNKNOWN_CLASS).sum(), int),
                            im.pred_boxes, im.pred_scores, np.zeros(len(im.pred_scores), int), im.size_scale) for im in ims]
            h["missing_pad_R10"] = recall_at(build_table(sub, None, class_agnostic=True), a.conf_op, 0)
        h["merge"] = name
        rows.append(h)
        print(name, flush=True)
    H = pd.concat(rows)
    out = ensure_dir(REPORTS / "partie1" / "merge_diagnostic")
    H.to_csv(out / f"{a.exp}_{a.split}_{'-'.join(sources)}_{a.factor}.csv", index=False)
    cols = ["merge", "source", "agn_AP50", "agn_R50_op", "agn_R10_op", "agn_P50_op", "agn_FPimg_op", "median_pred_side_px", "median_gt_side_px"]
    print(H[[c for c in cols if c in H]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
