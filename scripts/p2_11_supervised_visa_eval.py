"""Part 2, step 11b: evaluate the supervised YOLO-seg model (E110) on VisA test halves A and B,
with the SAME metrics and output format as the unsupervised methods (I-AUROC, P-AUROC, PRO; npz)."""
from __future__ import annotations

import json

import cv2
import numpy as np

from pcbdet.anomaly import metrics as M
from pcbdet.common.paths import EXPERIMENTS, INTERIM, ROOT
from pcbdet.data.records import load_records
from pcbdet.pcba.supervised import TiledSegmenter

MAP_SIZE = 256


def main() -> None:
    exp = sorted(EXPERIMENTS.glob("E110_*"))[0]
    seg = TiledSegmenter(exp / "train" / "weights" / "best.pt")
    recs = load_records(INTERIM / "records_visa.jsonl")
    summary = {}
    for cat in ["pcb1", "pcb2", "pcb3", "pcb4"]:
        test = [r for r in recs if r.meta["category"] == cat and r.split in ("test_a", "test_b")]
        scores, maps, masks, labels, halves = [], [], [], [], []
        for r in test:
            img = cv2.imread(str(r.abspath), cv2.IMREAD_COLOR)
            s, full, _ = seg(img)
            scores.append(s)
            maps.append(cv2.resize(full, (MAP_SIZE, MAP_SIZE), interpolation=cv2.INTER_AREA))
            m = cv2.imread(str(ROOT / r.meta["mask"]), cv2.IMREAD_GRAYSCALE) if r.meta.get("mask") else np.zeros(img.shape[:2], np.uint8)
            masks.append(cv2.resize((m > 0).astype(np.uint8), (MAP_SIZE, MAP_SIZE), interpolation=cv2.INTER_NEAREST))
            labels.append(1 if r.meta["label"] == "anomaly" else 0)
            halves.append(r.split)
        scores, labels, halves = np.array(scores), np.array(labels), np.array(halves)
        b = halves == "test_b"
        sub = lambda xs: [x for x, k in zip(xs, b) if k]
        res = {"half_B": dict(I_AUROC=M.image_auroc(scores[b], labels[b]), P_AUROC=M.pixel_auroc(sub(maps), sub(masks)),
                              PRO=M.pro_auc(sub(maps), sub(masks)))}
        a = ~b
        th = M.threshold_for_tpr(scores[a], labels[a], 0.95)
        pb = scores[b] >= th
        res["B_at_recall95_on_A"] = dict(threshold=th, recall=float(pb[labels[b] == 1].mean()), fpr=float(pb[labels[b] == 0].mean()))
        summary[cat] = res
        np.savez_compressed(exp / f"{cat}_outputs.npz", image_ids=np.array([r.image_id for r in test]), scores=scores,
                            maps=np.stack(maps).astype(np.float16), labels=labels, halves=halves)
        print(cat, json.dumps(res), flush=True)
    summary["mean_half_B"] = {m: float(np.mean([summary[c]["half_B"][m] for c in ["pcb1", "pcb2", "pcb3", "pcb4"]])) for m in ("I_AUROC", "P_AUROC", "PRO")}
    (exp / "summary_eval.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary["mean_half_B"], indent=1))


if __name__ == "__main__":
    main()
