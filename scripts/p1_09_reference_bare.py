"""Reference (golden-template) comparison on BARE boards: PKU (template photo per board) and DeepPCB
(aligned template per test image). Same evaluator as the YOLO detector -> directly comparable.

anomaly map = |aligned test - template| (Lab colour distance), blurred
boxes       = connected components of (map > t_low) ; score = max of the map inside the component
The threshold for the operating point is chosen on the VALIDATION split for a target recall.
Outputs: results/experiments/E050_reference_bare/{eval_*.csv, preds_*.jsonl, examples.jpg}
"""
from __future__ import annotations

import json

import cv2
import numpy as np
import pandas as pd

from pcbdet.common.paths import EXPERIMENTS, ensure_dir
from pcbdet.eval.detection import ImageEval, build_table, conf_for_recall, evaluate, recall_at
from pcbdet.eval.runner import load_split
from pcbdet.data.taxonomy import Taxonomy
from pcbdet.reference.compare import to_lab
from pcbdet.reference.registration import register

OUT = ensure_dir(EXPERIMENTS / "E050_reference_bare")


def diff_map(test: np.ndarray, tmpl: np.ndarray, align: bool) -> tuple[np.ndarray, float]:
    H, W = tmpl.shape[:2]
    cc = 1.0
    if align:
        reg = register(test, tmpl)
        test = reg.warp(test, (H, W))
        cc = reg.ecc
    d = np.linalg.norm(to_lab(test) - to_lab(tmpl), axis=2)
    return cv2.GaussianBlur(d, (0, 0), 1.5), cc


def boxes_from_map(m: np.ndarray, t_low: float, min_area: int = 6, dilate: int = 5, open_px: int = 0):
    b = (m > t_low).astype(np.uint8)
    if open_px:  # remove 1-2 px edge jitter (residual misalignment of binarised images)
        b = cv2.morphologyEx(b, cv2.MORPH_OPEN, np.ones((open_px, open_px), np.uint8))
    if dilate:
        b = cv2.dilate(b, np.ones((dilate, dilate), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
    boxes, scores = [], []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a < min_area:
            continue
        boxes.append([x, y, x + w, y + h])
        scores.append(float(m[lab == i].max()))
    return np.array(boxes, float).reshape(-1, 4), np.array(scores, float)


def run(source: str, split: str, t_low: float, align: bool, open_px: int = 0) -> list[ImageEval]:
    recs = load_split(split, [source])
    tmpl = {}
    idx = Taxonomy.load().index
    ims = []
    for r in recs:
        if r.meta.get("template"):
            continue
        if source == "pku":
            key = r.group
            if key not in tmpl:
                t = next(x for x in recs if x.meta.get("template") and x.group == key)
                tmpl[key] = cv2.imread(str(t.abspath))
            T = tmpl[key]
        else:  # deeppcb: own aligned template
            from pcbdet.common.paths import ROOT
            T = cv2.imread(str(ROOT / r.meta["template_path"]))
        img = cv2.imread(str(r.abspath))
        m, cc = diff_map(img, T, align)
        b, s = boxes_from_map(m, t_low, open_px=open_px)
        s = s / 100.0  # Lab distance -> pseudo-confidence (monotone, only ranks matter)
        ims.append(ImageEval(r.image_id, source, r.boxes_array(), np.array([idx[c] for c in r.classes()]), b, s,
                             np.zeros(len(s), int), size_scale=0.5 if source == "pku" else 1.0))
    return ims


def main() -> None:
    rows, ops = [], {}
    for source, t_low, align, open_px in [("pku", 12.0, True, 0), ("deeppcb", 60.0, False, 3)]:
        val = run(source, "val", t_low, align, open_px)
        tab = build_table(val, None, class_agnostic=True)
        thr = conf_for_recall(tab, 0.95, 0)          # lenient IoU (0.1): defect found
        ops[source] = thr
        test = run(source, "test", t_low, align, open_px)
        tax = Taxonomy.load()
        df = evaluate(test, tax.classes, tax.annotated[source], conf_op=thr, tag={"method": "reference", "source": source}).frame()
        df = df[df.scope.isin(["agnostic", "image"])]
        rows.append(df)
        t = build_table(test, None, class_agnostic=True)
        print(source, "thr", round(thr, 3), "test recall@IoU0.1", round(recall_at(t, thr, 0), 3), "recall@IoU0.5", round(recall_at(t, thr, 1), 3))
    out = pd.concat(rows)
    out.to_csv(OUT / "eval_test_agnostic.csv", index=False)
    (OUT / "operating_thresholds.json").write_text(json.dumps(ops, indent=1), encoding="utf-8")
    print(out[out["size"].eq("all")][["source", "scope", "AP10", "AP50", "R10_op", "R50_op", "P10_op", "FPimg10_op",
                                     "img_recall_op", "clean_false_alarm_op"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
