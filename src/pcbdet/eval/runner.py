"""Evaluation driver: run a predictor on the ORIGINAL images of a split, cache predictions, score them.

Predictions are cached as JSONL (one line per image) in results/experiments/<exp>/preds/<tag>.jsonl so that
thresholds / matching rules can be changed later without re-running the network.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import pandas as pd

from pcbdet.common.io import read_yaml
from pcbdet.common.paths import CONFIGS, INTERIM
from pcbdet.data.records import ImageRecord, load_records
from pcbdet.data.taxonomy import Taxonomy
from pcbdet.eval.detection import ImageEval, evaluate
from pcbdet.infer.tiled import Detections

UNKNOWN_CLASS = -1  # GT class absent from the model's taxonomy (e.g. PCB-Defect "missing_pad")


def training_factors() -> dict[str, float]:
    return dict(read_yaml(CONFIGS / "data_p1.yaml")["scale_factors"])


def load_split(split: str, sources: list[str], include_templates: bool = True) -> list[ImageRecord]:
    out = []
    for s in sources:
        for r in load_records(INTERIM / f"records_final_{s}.jsonl"):
            if r.split == split and (include_templates or not r.meta.get("template")):
                out.append(r)
    return out


def predict_records(predictor: Callable, records: list[ImageRecord], factor_fn: Callable[[ImageRecord], float | list],
                    cache: Path | None = None, force: bool = False, log_every: int = 200) -> dict[str, Detections]:
    done: dict[str, Detections] = {}
    if cache and cache.exists() and not force:
        for line in cache.read_text(encoding="utf-8").splitlines():
            d = json.loads(line)
            done[d["image_id"]] = Detections.from_dict(d)
    todo = [r for r in records if r.image_id not in done]
    if todo:
        if cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
        f = open(cache, "a", encoding="utf-8") if cache else None
        t0 = time.time()
        for k, r in enumerate(todo):
            img = cv2.imread(str(r.abspath), cv2.IMREAD_COLOR)
            fac = factor_fn(r)
            det = predictor(img, fac)
            done[r.image_id] = det
            if f:
                d = det.to_dict()
                d["image_id"] = r.image_id
                d["factor"] = fac
                f.write(json.dumps(d) + "\n")
            if log_every and (k + 1) % log_every == 0:
                print(f"  predicted {k + 1}/{len(todo)} ({(time.time() - t0) / (k + 1):.3f} s/img)", flush=True)
        if f:
            f.close()
    return done


def image_evals(records: list[ImageRecord], preds: dict[str, Detections], factor_fn) -> list[ImageEval]:
    idx = Taxonomy.load().index
    out = []
    for r in records:
        d = preds[r.image_id]
        gb = r.boxes_array()
        gc = np.array([idx.get(c, UNKNOWN_CLASS) for c in r.classes()], int)
        fac = factor_fn(r)
        fac = float(np.mean(fac)) if isinstance(fac, (list, tuple)) else float(fac)
        out.append(ImageEval(r.image_id, r.source, gb, gc, d.boxes, d.scores, d.classes, size_scale=fac,
                             template=bool(r.meta.get("template"))))
    return out


def score(images: list[ImageEval], conf_op: float = 0.25, tag: dict | None = None,
          sources: list[str] | None = None, classes: list[str] | None = None) -> pd.DataFrame:
    """Per-source breakdown (+ 'ALL' over the shared classes)."""
    tax = Taxonomy.load()
    frames = []
    srcs = sources or sorted({im.source for im in images})
    for s in srcs:
        ims = [im for im in images if im.source == s]
        ev = classes or tax.annotated[s]
        frames.append(evaluate(ims, tax.classes, ev, conf_op, dict(tag or {}, source=s)).frame())
    if len(srcs) > 1:
        frames.append(evaluate(images, tax.classes, classes or tax.shared, conf_op, dict(tag or {}, source="ALL(shared)")).frame())
    return pd.concat(frames, ignore_index=True)


def headline(df: pd.DataFrame) -> pd.DataFrame:
    """Compact table: per source, mAP50 / mAP50-95 over classes, agnostic AP50 and recall at op."""
    rows = []
    for s, d in df.groupby("source", sort=False):
        m = d[(d.scope == "mean") & (d["size"] == "all")]
        a = d[(d.scope == "agnostic") & (d["size"] == "all")]
        im = d[d.scope == "image"]
        rows.append(dict(source=s, mAP50=m.AP50.iloc[0] if len(m) else np.nan, mAP50_95=m.AP50_95.iloc[0] if len(m) else np.nan,
                         agn_AP50=a.AP50.iloc[0] if len(a) else np.nan, agn_AP10=a.AP10.iloc[0] if len(a) else np.nan,
                         agn_R50_op=a.R50_op.iloc[0] if len(a) else np.nan, agn_P50_op=a.P50_op.iloc[0] if len(a) else np.nan,
                         agn_FPimg_op=a.FPimg50_op.iloc[0] if len(a) else np.nan,
                         img_recall=im.img_recall_op.iloc[0] if len(im) else np.nan,
                         clean_FA=im.clean_false_alarm_op.iloc[0] if len(im) else np.nan))
    return pd.DataFrame(rows)
