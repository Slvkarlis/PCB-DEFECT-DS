"""Step 6 (Part 1): categorise false negatives (FN) and false positives (FP) of a model at an
operating point, from cached predictions (no re-inference).

FN causes (each missed GT box, first matching rule wins):
  wrong_class  : a prediction of ANOTHER class overlaps it (IoU >= 0.5) above the threshold
  poor_box     : a prediction overlaps it only loosely (0.1 <= IoU < 0.5) above the threshold
  low_score    : a matching prediction exists (IoU >= 0.5) but below the threshold
  tiny         : apparent size in the network input < 12 px and none of the above
  missed       : nothing at all
FP causes (each prediction above threshold not matched to a GT of its class at IoU 0.5):
  duplicate    : IoU >= 0.5 with a GT already matched by a better prediction of the same class
  wrong_class  : IoU >= 0.5 with a GT of another class
  poor_box     : 0.1 <= IoU < 0.5 with a GT
  background   : no GT around -> sheet of the most confident ones for visual review
                 (true pattern confusion vs. real defect missing from the labels)
Outputs: results/experiments/<exp>/errors/<tag>_{fn,fp}.csv, *_summary.csv, sheets fn_*.jpg / fp_bg_*.jpg
"""
from __future__ import annotations

import argparse

import cv2
import numpy as np
import pandas as pd

from pcbdet.common.boxes import iou_matrix
from pcbdet.common.paths import ensure_dir
from pcbdet.data.taxonomy import Taxonomy
from pcbdet.eval.runner import image_evals, load_split, predict_records, training_factors
from pcbdet.viz.sheets import crop_with_box, grid, imread_cached

TINY = 12.0


def analyse(images, records, names, conf: float):
    rec = {r.image_id: r for r in records}
    fn_rows, fp_rows = [], []
    for im in images:
        keep = im.pred_scores >= conf
        pb, ps, pc = im.pred_boxes, im.pred_scores, im.pred_cls
        gb, gc = im.gt_boxes, im.gt_cls
        iou = iou_matrix(gb, pb) if len(gb) and len(pb) else np.zeros((len(gb), len(pb)))
        # greedy same-class matching at IoU 0.5 among kept predictions (COCO order)
        matched_gt, matched_pred = {}, set()
        for p in np.argsort(-ps):
            if not keep[p]:
                continue
            cand = [(iou[g, p], g) for g in range(len(gb)) if g not in matched_gt and gc[g] == pc[p] and iou[g, p] >= 0.5]
            if cand:
                _, g = max(cand)
                matched_gt[g] = p
                matched_pred.add(p)
        for g in range(len(gb)):
            if g in matched_gt:
                continue
            size = float(np.sqrt(max(gb[g, 2] - gb[g, 0], 0) * max(gb[g, 3] - gb[g, 1], 0)) * im.size_scale)
            row = iou[g] if len(pb) else np.zeros(0)
            other_cls = (row >= 0.5) & keep & (pc != gc[g]) if len(pb) else np.zeros(0, bool)
            loose = (row >= 0.1) & (row < 0.5) & keep if len(pb) else np.zeros(0, bool)
            low = (row >= 0.5) & ~keep & (pc == gc[g]) if len(pb) else np.zeros(0, bool)
            if other_cls.any():
                cause = "wrong_class"
            elif loose.any():
                cause = "poor_box"
            elif low.any():
                cause = "low_score"
            elif size < TINY:
                cause = "tiny"
            else:
                cause = "missed"
            name = names[gc[g]] if gc[g] >= 0 else "unseen_class"
            fn_rows.append(dict(image_id=im.image_id, source=im.source, cls=name, cause=cause, size_px=size,
                                box=gb[g].tolist(), best_iou=float(row.max()) if len(row) else 0.0))
        for p in np.where(keep)[0]:
            if p in matched_pred:
                continue
            col = iou[:, p] if len(gb) else np.zeros(0)
            if len(col) and ((col >= 0.5) & (gc == pc[p])).any():
                cause = "duplicate"
            elif len(col) and ((col >= 0.5) & (gc != pc[p])).any():
                cause = "wrong_class"
            elif len(col) and (col >= 0.1).any():
                cause = "poor_box"
            else:
                cause = "background"
            fp_rows.append(dict(image_id=im.image_id, source=im.source, cls=names[pc[p]], cause=cause, score=float(ps[p]),
                                box=pb[p].tolist(), template=im.template))
    return pd.DataFrame(fn_rows), pd.DataFrame(fp_rows), rec


def sheet(df: pd.DataFrame, rec: dict, n: int, title: str, sort_col: str | None = None):
    if sort_col:
        df = df.sort_values(sort_col, ascending=False)
    tiles = []
    for _, row in df.head(n).iterrows():
        r = rec[row.image_id]
        img = imread_cached(r.abspath)
        lab = f"{row.cls[:12]} {row.get('score', row.get('size_px', 0)):.2f}"
        tiles.append(crop_with_box(img, row.box, context=4.0, min_side=48, thumb=150, label=lab))
    return grid(tiles, 8, title)


def main() -> None:
    from pcbdet.common.paths import EXPERIMENTS

    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--sources", default="dspcbsd,pku,deeppcb")
    ap.add_argument("--tag", default=None, help="prediction cache tag (default <split>_tiled)")
    ap.add_argument("--conf", type=float, default=0.25)
    a = ap.parse_args()
    exp = sorted(EXPERIMENTS.glob(f"{a.exp}_*"))[0]
    sources = a.sources.split(",")
    tag = a.tag or f"{a.split}_tiled"
    recs = load_split(a.split, sources)
    tf = training_factors()
    factor_fn = lambda r: tf.get(r.source, 1.0)
    preds = predict_records(None, recs, factor_fn, cache=exp / "preds" / f"{tag}_{'-'.join(sources)}.jsonl")
    ims = image_evals(recs, preds, factor_fn)
    names = Taxonomy.load().classes
    fn, fp, rec = analyse(ims, recs, names, a.conf)
    out = ensure_dir(exp / "errors")
    fn.to_csv(out / f"{tag}_fn.csv", index=False)
    fp.to_csv(out / f"{tag}_fp.csv", index=False)
    s1 = fn.groupby(["source", "cause"]).size().unstack(fill_value=0)
    s2 = fp.groupby(["source", "cause"]).size().unstack(fill_value=0)
    n_img = pd.Series({s: sum(1 for r in recs if r.source == s) for s in sources}, name="images")
    summ = pd.concat({"FN": s1, "FP": s2}, axis=1)
    summ[("info", "images")] = summ.index.map(n_img)
    summ.to_csv(out / f"{tag}_summary.csv")
    print(summ.to_string())
    print(fn.groupby(["cls", "cause"]).size().unstack(fill_value=0).to_string())
    for s in sources:
        f = fn[fn.source == s]
        if len(f):
            cv2.imwrite(str(out / f"{tag}_fn_{s}.jpg"),
                        sheet(f.sample(min(40, len(f)), random_state=0), rec, 40, f"{a.exp} {s}: missed defects (FN) at conf {a.conf}"))
        g = fp[(fp.source == s) & (fp.cause == "background")]
        if len(g):
            cv2.imwrite(str(out / f"{tag}_fp_bg_{s}.jpg"), sheet(g, rec, 40, f"{a.exp} {s}: most confident background false positives", "score"))


if __name__ == "__main__":
    main()
