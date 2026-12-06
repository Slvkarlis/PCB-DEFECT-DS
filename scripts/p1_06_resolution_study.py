"""Test the "resolution collapse" diagnosis (user problems 1 and 4) on the PKU TEST boards (06, 11).

Same model size (YOLO11n), same boards, same training augmentations:
  E000  = whole photo shrunk to 640 px (first attempt)      -> WholeImagePredictor
  E000b = photo x0.5 cut in 640 px tiles                     -> TiledPredictor
Studies
  A. imgsz sweep for E000 (640..2560) / scale-factor sweep for E000b  -> "input size changes detections"
  B. crop-size sweep: the SAME defects inside crops of 640..full px given to each pipeline
     (the whole-image pipeline rescales every crop to 640, so the defect's apparent size changes
      with the crop size; the tiled pipeline keeps it constant)
  C. recall per defect-size bucket (false negatives) for the best setting of each pipeline
Outputs: results/figures/p1_resolution_*.png, results/resolution_study.json
(2026-11-12: rerun with the corrected tile merge, D016; old results kept as *_oldmerge.*)
"""
from __future__ import annotations

import json

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pcbdet.common.paths import EXPERIMENTS, FIGURES, REPORTS, ensure_dir
from pcbdet.eval.detection import IOU_ALL, ImageEval, build_table, recall_at, average_precision
from pcbdet.eval.runner import image_evals, load_split, predict_records
from pcbdet.infer.backends import UltralyticsBackend
from pcbdet.infer.tiled import TiledPredictor, WholeImagePredictor

CONF = 0.25


def exp_dir(i):
    return sorted(EXPERIMENTS.glob(f"{i}_*"))[0]


def agn_metrics(ims: list[ImageEval]) -> dict:
    t = build_table(ims, None, class_agnostic=True)
    ap = average_precision(t)
    return dict(AP50=ap[1], AP10=ap[0], R50=recall_at(t, CONF, 1), R10=recall_at(t, CONF, 0))


def cls_map(ims: list[ImageEval]) -> float:
    aps = []
    for c in sorted({int(c) for im in ims for c in im.gt_cls}):
        aps.append(average_precision(build_table(ims, [c]))[1])
    return float(np.nanmean(aps))


def crops_around_defects(recs, size: int, seed: int = 0):
    """For each image, one crop of `size` px (or the full image) centred on a random defect.
    Returns list of (record, crop image, crop boxes, crop classes)."""
    rng = np.random.default_rng(seed)
    out = []
    for r in recs:
        if r.meta.get("template") or not r.boxes:
            continue
        img = cv2.imread(str(r.abspath))
        H, W = img.shape[:2]
        b = r.boxes_array()
        if size >= max(H, W):
            out.append((r, img, b, r.classes()))
            continue
        k = rng.integers(len(b))
        cx, cy = (b[k, 0] + b[k, 2]) / 2, (b[k, 1] + b[k, 3]) / 2
        x0 = int(np.clip(cx - size / 2 + rng.integers(-size // 4, size // 4 + 1), 0, max(W - size, 0)))
        y0 = int(np.clip(cy - size / 2 + rng.integers(-size // 4, size // 4 + 1), 0, max(H - size, 0)))
        crop = img[y0:y0 + size, x0:x0 + size]
        bb = b - [x0, y0, x0, y0]
        inside = (bb[:, 0] >= 0) & (bb[:, 1] >= 0) & (bb[:, 2] <= crop.shape[1]) & (bb[:, 3] <= crop.shape[0])
        cls = [c for c, i in zip(r.classes(), inside) if i]
        out.append((r, crop, bb[inside], cls))
    return out


def main() -> None:
    ensure_dir(FIGURES)
    from pcbdet.data.taxonomy import Taxonomy

    idx = Taxonomy.load().index
    recs = load_split("test", ["pku"])
    w0 = exp_dir("E000") / "train/weights/best.pt"
    w1 = exp_dir("E000b") / "train/weights/best.pt"
    res = {"imgsz_sweep": [], "factor_sweep": [], "crop_sweep": [], "size_buckets": {}}

    # ---- A. input size sweeps on full test images
    for imgsz in [640, 960, 1280, 1920, 2560]:
        p = WholeImagePredictor(w0, imgsz=imgsz)
        pr = predict_records(p, recs, lambda r: 1.0, cache=exp_dir("E000") / "preds" / f"test_whole_imgsz{imgsz}_pku.jsonl", log_every=0)
        ims = image_evals(recs, pr, lambda r: imgsz / max(r.width, r.height))
        m = agn_metrics(ims)
        m.update(mAP50=cls_map(ims), imgsz=imgsz, apparent_factor=float(np.median([imgsz / max(r.width, r.height) for r in recs])))
        res["imgsz_sweep"].append(m)
        print("E000 imgsz", imgsz, {k: round(v, 3) for k, v in m.items()}, flush=True)
    tp = TiledPredictor(UltralyticsBackend(w1), merge_min_ratio=0.8)  # D016
    for mult in [0.35, 0.5, 0.71, 1.0, 1.41, 2.0]:
        f = 0.5 * mult
        pr = predict_records(tp, recs, lambda r: f, cache=exp_dir("E000b") / "preds" / f"test_tiled_f{f:g}_pku_mr0.8.jsonl", log_every=0)
        ims = image_evals(recs, pr, lambda r: f)
        m = agn_metrics(ims)
        m.update(mAP50=cls_map(ims), factor=f, mult=mult)
        res["factor_sweep"].append(m)
        print("E000b factor", f, {k: round(v, 3) for k, v in m.items()}, flush=True)

    # ---- B. crop-size sweep (same defects, different image sizes)
    wp = WholeImagePredictor(w0, imgsz=640)
    for size in [640, 1024, 1536, 2048, 99999]:
        items = crops_around_defects(recs, size)
        for name, pred, fac in [("whole640", wp, lambda: 1.0), ("tiled_x0.5", tp, lambda: 0.5)]:
            ims = []
            for r, crop, bb, cls in items:
                d = pred(crop, fac())
                ims.append(ImageEval(r.image_id, "pku", bb, np.array([idx[c] for c in cls], int), d.boxes, d.scores, d.classes))
            m = agn_metrics(ims)
            m.update(pipeline=name, crop=size if size < 99999 else "full", n_gt=int(sum(len(i.gt_boxes) for i in ims)))
            res["crop_sweep"].append(m)
            print("crop", size, name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in m.items()}, flush=True)

    # ---- C. recall per apparent defect size (best setting of each pipeline)
    for name, cache, fac in [("whole640", exp_dir("E000") / "preds" / "test_whole_imgsz640_pku.jsonl", None),
                             ("tiled_x0.5", exp_dir("E000b") / "preds" / "test_tiled_f0.5_pku_mr0.8.jsonl", 0.5)]:
        pr = predict_records(None, recs, lambda r: 1.0, cache=cache)
        # apparent size of each GT in the network input = original size x effective factor
        ims = image_evals(recs, pr, (lambda r: 640 / max(r.width, r.height)) if fac is None else (lambda r: fac))
        t = build_table(ims, None, class_agnostic=True)
        sizes = t.gt_size
        bins = [0, 8, 12, 16, 24, 32, 48, 64, 1e9]
        rows = []
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = (sizes >= lo) & (sizes < hi)
            if m.sum():
                rows.append(dict(lo=lo, hi=hi, n=int(m.sum()), R50=float((t.gt_match_score[m, 1] >= CONF).mean()),
                                 R10=float((t.gt_match_score[m, 0] >= CONF).mean())))
        res["size_buckets"][name] = rows
        print(name, rows, flush=True)

    (REPORTS / "resolution_study.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    plot(res)


def plot(res: dict) -> None:
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
    a = pd.DataFrame(res["imgsz_sweep"])
    b = pd.DataFrame(res["factor_sweep"])
    ax[0].plot(a.apparent_factor, a.R50, "o-", label="E000 image entière (imgsz 640→2560)")
    ax[0].plot(b.factor, b.R50, "s-", label="E000b tuiles (facteur ×0,18→×1)")
    ax[0].axvline(640 / 3000, color="C0", ls=":", lw=1)
    ax[0].axvline(0.5, color="C1", ls=":", lw=1)
    ax[0].set_xscale("log")
    ax[0].set_xlabel("facteur d'échelle effectif (pixels réseau / pixels photo)")
    ax[0].set_ylabel(f"rappel (IoU≥0,5, conf≥{CONF})")
    ax[0].set_title("A. Rappel selon l'échelle d'entrée (cartes PKU de test)")
    ax[0].legend(fontsize=8)
    c = pd.DataFrame(res["crop_sweep"])
    for name, d in c.groupby("pipeline"):
        ax[1].plot(range(len(d)), d.R50, "o-", label=name)
    ax[1].set_xticks(range(len(c.crop.unique())))
    ax[1].set_xticklabels([str(x) for x in c.crop.unique()])
    ax[1].set_xlabel("taille de l'image donnée au détecteur (px, recadrage autour des défauts)")
    ax[1].set_ylabel("rappel (IoU≥0,5)")
    ax[1].set_title("B. Mêmes défauts, image plus ou moins grande")
    ax[1].legend()
    for name, rows in res["size_buckets"].items():
        d = pd.DataFrame(rows)
        lab = [f"{int(lo)}-{int(hi) if hi < 1e8 else '∞'}" for lo, hi in zip(d.lo, d.hi)]
        ax[2].plot(lab, d.R50, "o-", label=f"{name} (IoU≥0,5)")
    ax[2].set_xlabel("taille apparente du défaut dans l'entrée du réseau (px)")
    ax[2].set_ylabel("rappel")
    ax[2].set_title("C. Rappel selon la taille apparente")
    ax[2].legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "p1_resolution_study.png", dpi=130)


if __name__ == "__main__":
    main()
