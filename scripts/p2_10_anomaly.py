"""Part 2, step 10: unsupervised anomaly detection on VisA pcb1..pcb4.

Methods (trained on NORMAL images only):
  E100 patchcore_wrn50_256 : PatchCore, WideResNet50 layer2+3, 256x256 input, coreset 10 %
  E101 patchcore_wrn50_512 : same at 512x512 (4x more patches -> random 25 % of patches, then coreset 4 % = 1 % overall)
  E102 dinov2s_knn_448     : DINOv2 ViT-S/14 patch tokens, 448x448, cosine kNN, top-1 % image score
Metrics: I-AUROC, P-AUROC, PRO(0.3) on the official test set (for comparison with the literature)
and on half B (Part 2 comparison). Thresholds: chosen on half A (normal FPR / target recall).
Saves per-image scores + anomaly maps (256x256, float16) for the fusion step.

Run: ./.venv/Scripts/python.exe -I scripts/p2_10_anomaly.py --method E100 [--cats pcb1,pcb2]
"""
from __future__ import annotations

import argparse
import json
import time

import cv2
import numpy as np
import torch

from pcbdet.anomaly import metrics as M
from pcbdet.anomaly.features import DinoV2Features, WRN50Features
from pcbdet.anomaly.patchcore import MemoryBankAD
from pcbdet.common.paths import EXPERIMENTS, INTERIM, ROOT, ensure_dir
from pcbdet.common.seed import set_seed
from pcbdet.data.records import load_records

METHODS = {
    "E100": dict(name="patchcore_wrn50_256", ext="wrn50", size=256, ratio=0.10, metric="l2", score="max"),
    "E101": dict(name="patchcore_wrn50_512", ext="wrn50", size=512, ratio=0.04, metric="l2", score="max", subsample=0.25),
    "E102": dict(name="dinov2s_knn_448", ext="dinov2s", size=448, ratio=1.0, metric="cos", score="top1"),
}
MAP_SIZE = 256  # resolution of saved maps / pixel metrics


def load_imgs(recs, size):
    out = []
    for r in recs:
        im = cv2.imread(str(r.abspath), cv2.IMREAD_COLOR)
        out.append(cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA))
    return out


def load_mask(r):
    if not r.meta.get("mask"):
        return np.zeros((MAP_SIZE, MAP_SIZE), np.uint8)
    m = cv2.imread(str(ROOT / r.meta["mask"]), cv2.IMREAD_GRAYSCALE)
    return (cv2.resize((m > 0).astype(np.uint8), (MAP_SIZE, MAP_SIZE), interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8)


def evaluate_subset(scores, maps, masks, labels) -> dict:
    return dict(I_AUROC=M.image_auroc(scores, labels), P_AUROC=M.pixel_auroc(maps, masks), PRO=M.pro_auc(maps, masks),
                n=int(len(labels)), n_anom=int(labels.sum()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=list(METHODS))
    ap.add_argument("--cats", default="pcb1,pcb2,pcb3,pcb4")
    a = ap.parse_args()
    cfg = METHODS[a.method]
    set_seed(0)
    out = ensure_dir(EXPERIMENTS / f"{a.method}_{cfg['name']}")
    (out / "config.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    recs_all = load_records(INTERIM / "records_visa.jsonl")
    ext = WRN50Features() if cfg["ext"] == "wrn50" else DinoV2Features()
    summary = {}
    for cat in a.cats.split(","):
        t0 = time.time()
        recs = [r for r in recs_all if r.meta["category"] == cat]
        train = [r for r in recs if r.split == "train"]
        test = [r for r in recs if r.split in ("test_a", "test_b")]
        model = MemoryBankAD(ext, (cfg["size"], cfg["size"]), cfg["ratio"], cfg["metric"], "max" if cfg["score"] == "max" else "top1",
                             patch_subsample=cfg.get("subsample", 1.0))
        model.fit(load_imgs(train, cfg["size"]))
        t_fit = time.time() - t0
        timgs = load_imgs(test, cfg["size"])
        t1 = time.time()
        res = model.predict(timgs, out_size=(MAP_SIZE, MAP_SIZE))
        t_pred = (time.time() - t1) / len(test)
        labels = np.array([1 if r.meta["label"] == "anomaly" else 0 for r in test])
        masks = [load_mask(r) for r in test]
        halves = np.array([r.split for r in test])
        s = {"bank_size": int(model.bank.shape[0]), "fit_s": round(t_fit, 1), "pred_s_per_img": round(t_pred, 4)}
        s["official_test"] = evaluate_subset(res.image_scores, res.maps, masks, labels)
        b = halves == "test_b"
        s["half_B"] = evaluate_subset(res.image_scores[b], [m for m, k in zip(res.maps, b) if k], [m for m, k in zip(masks, b) if k], labels[b])
        # thresholds chosen on half A, applied on half B
        aidx = halves == "test_a"
        sa, la = res.image_scores[aidx], labels[aidx]
        th = {"fpr5_on_A_normals": M.threshold_for_fpr(sa[la == 0], 0.05), "recall95_on_A": M.threshold_for_tpr(sa, la, 0.95)}
        for k, t in th.items():
            pb = res.image_scores[b] >= t
            s[f"B_at_{k}"] = dict(threshold=t, recall=float(pb[labels[b] == 1].mean()), fpr=float(pb[labels[b] == 0].mean()))
        summary[cat] = s
        np.savez_compressed(out / f"{cat}_outputs.npz", image_ids=np.array([r.image_id for r in test]), scores=res.image_scores,
                            maps=np.stack(res.maps).astype(np.float16), labels=labels, halves=halves)
        print(cat, json.dumps(s), flush=True)
        del model
        torch.cuda.empty_cache()
    # mean over categories
    for key in ("official_test", "half_B"):
        summary[f"mean_{key}"] = {m: float(np.mean([summary[c][key][m] for c in a.cats.split(",")])) for m in ("I_AUROC", "P_AUROC", "PRO")}
    (out / f"summary_{a.cats.replace(',', '-')}.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    prev = {}
    if (out / "summary.json").exists():
        prev = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    prev.update(summary)
    (out / "summary.json").write_text(json.dumps(prev, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k.startswith("mean")}, indent=1))


if __name__ == "__main__":
    main()
