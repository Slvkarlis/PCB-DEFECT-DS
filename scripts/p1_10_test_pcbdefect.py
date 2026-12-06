"""Step 6 (Part 1): FINAL external test on PCB-Defect (never seen in training / model selection).

The boards are unseen (22 hand-made layouts, flatbed scans) -> tests generalisation AND the scale
problem. Scale strategies compared (how the image is rescaled before tiling):
  native      factor 1.0 (no rescaling)
  whole640    the first-attempt way: whole image letterboxed to 640 px by Ultralytics
  auto        per-image estimate from the dominant trace width (target 12 px)
  calibrated  ONE factor for the whole set = median of the per-image auto estimates (= calibrating a
              new inspection station once with unlabeled images)
  multi       several factors merged (0.25 .. 0.7), no estimate needed
  oracle      factor that brings the median GT defect size to ~30 px (uses labels: reference only)
Metrics: 5 shared classes (class-wise), class-agnostic incl. the UNSEEN class missing_pad, recall of
missing_pad alone, per-layout breakdown.
Output: results/experiments/<exp>/eval/pcbdefect_<strategy>.csv + summary json
"""
from __future__ import annotations

import argparse
import json

import cv2
import numpy as np
import pandas as pd

from pcbdet.common.paths import EXPERIMENTS
from pcbdet.data.taxonomy import Taxonomy
from pcbdet.eval.detection import build_table, recall_at
from pcbdet.eval.runner import UNKNOWN_CLASS, headline, image_evals, load_split, predict_records, score
from pcbdet.infer.autoscale import estimate_trace_width
from pcbdet.infer.backends import UltralyticsBackend
from pcbdet.infer.tiled import TiledPredictor, WholeImagePredictor


def auto_factors(recs, cache_path) -> dict[str, float]:
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))
    out = {}
    for r in recs:
        e = estimate_trace_width(cv2.imread(str(r.abspath)))
        out[r.image_id] = float(np.clip(e.factor, 0.1, 4.0)) if e.factor else float("nan")
    cache_path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--strategies", default="native,auto,calibrated,multi,oracle")
    ap.add_argument("--conf-op", type=float, default=0.25)
    ap.add_argument("--weights", default="best.pt")
    ap.add_argument("--merge-ratio", type=float, default=0.8, help="NMM min score ratio (0 = old rule, D016)")
    ap.add_argument("--subset", default=None, help="key of data/processed/p1_adapt_pcbdefect/split.json (e.g. test_images, D015)")
    a = ap.parse_args()
    sfx = (f"_mr{a.merge_ratio:g}" if a.merge_ratio > 0 else "")
    exp = sorted(EXPERIMENTS.glob(f"{a.exp}_*"))[0]
    w = exp / "train" / "weights" / a.weights
    recs = load_split("test", ["pcbdefect"])
    af = auto_factors(recs, EXPERIMENTS / "pcbdefect_auto_factors.json")  # computed on ALL images (unlabeled)
    if a.subset:
        from pcbdet.common.paths import PROCESSED
        keep = set(json.loads((PROCESSED / "p1_adapt_pcbdefect" / "split.json").read_text(encoding="utf-8"))[a.subset])
        recs = [r for r in recs if r.image_id in keep]
        sfx_out = sfx + f"_{a.subset}"
    else:
        sfx_out = sfx
    calib = float(np.nanmedian(list(af.values())))
    oracle = {r.image_id: float(np.clip(30.0 / np.median(np.sqrt((r.boxes_array()[:, 2] - r.boxes_array()[:, 0]) *
                                                                    (r.boxes_array()[:, 3] - r.boxes_array()[:, 1]))), 0.1, 4))
              for r in recs}
    strategies = {
        "native": lambda r: 1.0,
        "auto": lambda r: af[r.image_id] if np.isfinite(af[r.image_id]) else calib,
        "calibrated": lambda r: calib,
        "multi": lambda r: [0.25, 0.35, 0.5, 0.7],
        "oracle": lambda r: oracle[r.image_id],
    }
    tax = Taxonomy.load()
    mp_id = None  # missing_pad is not a model class -> UNKNOWN_CLASS in GT
    rows, heads = [], []
    for name in a.strategies.split(","):
        if name == "whole640":
            pred, fn = WholeImagePredictor(w, imgsz=640), (lambda r: 1.0)
        else:
            pred, fn = TiledPredictor(UltralyticsBackend(w), merge_min_ratio=a.merge_ratio), strategies[name]
        preds = predict_records(pred, recs, fn, cache=exp / "preds" / f"pcbdefect_{name}{sfx if name != 'whole640' else ''}.jsonl", log_every=0)
        size_fn = (lambda r: 640 / max(r.width, r.height)) if name == "whole640" else fn
        ims = image_evals(recs, preds, size_fn)
        df = score(ims, a.conf_op, tag={"exp": a.exp, "strategy": name}, classes=tax.shared)
        # recall of the unseen class (class-agnostic matching restricted to missing_pad GTs)
        sub = [type(im)(im.image_id, im.source, im.gt_boxes[im.gt_cls == UNKNOWN_CLASS], np.zeros((im.gt_cls == UNKNOWN_CLASS).sum(), int),
                        im.pred_boxes, im.pred_scores, np.zeros(len(im.pred_scores), int), im.size_scale) for im in ims]
        t = build_table(sub, None, class_agnostic=True)
        df["missing_pad_R10_op"] = recall_at(t, a.conf_op, 0)
        df["missing_pad_R50_op"] = recall_at(t, a.conf_op, 1)
        # per-layout recall (agnostic, IoU 0.1 and 0.5): which new designs work
        lay = []
        for g in sorted({r.group for r in recs}):
            gi = [im for im, r in zip(ims, recs) if r.group == g]
            tg = build_table(gi, None, class_agnostic=True)
            lay.append(dict(strategy=name, layout=g, n_images=len(gi), n_gt=int(sum(len(im.gt_boxes) for im in gi)),
                            R10_op=recall_at(tg, a.conf_op, 0), R50_op=recall_at(tg, a.conf_op, 1)))
        df.attrs["layouts"] = lay
        rows.append(df)
        h = headline(df)
        h["strategy"] = name
        h["missing_pad_R10"] = recall_at(t, a.conf_op, 0)
        h["median_factor"] = float(np.median([np.mean(fn(r)) if name != "whole640" else 640 / max(r.width, r.height) for r in recs]))
        heads.append(h)
        print(h.round(3).to_string(index=False), flush=True)
    out = exp / "eval"
    out.mkdir(exist_ok=True)
    pd.concat(rows).to_csv(out / f"pcbdefect_all_strategies{sfx_out}.csv", index=False)
    pd.DataFrame([x for d in rows for x in d.attrs["layouts"]]).to_csv(out / f"pcbdefect_layouts{sfx_out}.csv", index=False)
    H = pd.concat(heads)
    H.to_csv(out / f"pcbdefect_headline{sfx_out}.csv", index=False)
    print(H[["strategy", "median_factor", "mAP50", "agn_AP50", "agn_AP10", "agn_R50_op", "agn_P50_op", "agn_FPimg_op", "missing_pad_R10"]].round(3).to_string(index=False))
    print("calibrated factor:", round(calib, 3), "| auto failures:", int(np.sum(~np.isfinite(list(af.values())))))


if __name__ == "__main__":
    main()
