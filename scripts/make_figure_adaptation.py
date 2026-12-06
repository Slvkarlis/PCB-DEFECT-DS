"""Course figure: the same PCB-Defect TEST scans (unseen layouts) before and after adaptation.

Left: E004 without adaptation. Right: E031 (adapted with 53 annotated images of the new station).
Green = ground truth, red = predictions above the operating threshold (0.25). Cached predictions only.
Also: the learning curve (defects found vs number of annotated images) from
results/partie1/adaptation_pcbdefect_shared.csv.
Outputs: docs/cours/figures/fig24_adaptation_avant_apres.jpg, docs/cours/figures/fig25_adaptation_courbe.png
"""
from __future__ import annotations

import json

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pcbdet.common.paths import EXPERIMENTS, PROCESSED, REPORTS, ROOT, ensure_dir
from pcbdet.eval.runner import load_split, predict_records

CONF = 0.25
OUT = ensure_dir(ROOT / "docs" / "cours" / "figures")


def draw(img, gt, pred, title):
    im = img.copy()
    t = max(2, int(round(max(im.shape[:2]) / 600)))
    for b in gt:
        cv2.rectangle(im, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 200, 0), t)
    for b in pred:
        cv2.rectangle(im, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 0, 255), t)
    s = 700 / max(im.shape[:2])
    im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    pad = np.full((40, im.shape[1], 3), 255, np.uint8)
    cv2.putText(pad, title, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    return np.vstack([pad, im])


def main() -> None:
    sp = json.loads((PROCESSED / "p1_adapt_pcbdefect" / "split.json").read_text(encoding="utf-8"))
    keep = set(sp["test_images"])
    recs = [r for r in load_split("test", ["pcbdefect"]) if r.image_id in keep]
    pa = predict_records(None, recs, lambda r: 1.0, cache=sorted(EXPERIMENTS.glob("E004_*"))[0] / "preds" / "pcbdefect_calibrated_mr0.8.jsonl")
    pb = predict_records(None, recs, lambda r: 1.0, cache=sorted(EXPERIMENTS.glob("E031_*"))[0] / "preds" / "pcbdefect_calibrated_mr0.8.jsonl")
    # one image from 3 different test layouts, picked by a fixed rule (median number of defects)
    rng = np.random.default_rng(0)
    layouts = sorted({r.group for r in recs})
    rows = []
    for g in rng.choice(layouts, 3, replace=False):
        rs = sorted([r for r in recs if r.group == g], key=lambda r: len(r.boxes))
        r = rs[len(rs) // 2]
        img = cv2.imread(str(r.abspath))
        gt = r.boxes_array()
        a, b = pa[r.image_id], pb[r.image_id]
        left = draw(img, gt, a.boxes[a.scores >= CONF], f"sans adaptation : {int((a.scores >= CONF).sum())} alarmes")
        right = draw(img, gt, b.boxes[b.scores >= CONF], f"adapte (53 images) : {int((b.scores >= CONF).sum())} alarmes")
        h = max(left.shape[0], right.shape[0])
        left = cv2.copyMakeBorder(left, 0, h - left.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        right = cv2.copyMakeBorder(right, 0, h - right.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        rows.append(np.hstack([left, np.full((h, 10, 3), 255, np.uint8), right]))
        print(r.image_id, g, len(gt), "GT")
    w = max(x.shape[1] for x in rows)
    rows = [cv2.copyMakeBorder(x, 0, 10, 0, w - x.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) for x in rows]
    cv2.imwrite(str(OUT / "fig24_adaptation_avant_apres.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])

    d = pd.read_csv(REPORTS / "partie1" / "adaptation_pcbdefect_shared.csv")
    d = d[d.base == "E004"]
    g = d.groupby("n_images").agg(R50=("R50", "mean"), R10=("R10", "mean"), FP=("FP_img", "mean"),
                                  R50min=("R50", "min"), R50max=("R50", "max")).reset_index()
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    x = np.arange(len(g))
    ax[0].plot(x, 100 * g.R10, "o-", label="à peu près au bon endroit (IoU ≥ 0,1)")
    ax[0].plot(x, 100 * g.R50, "s-", label="avec une bonne boîte (IoU ≥ 0,5)")
    ax[0].fill_between(x, 100 * g.R50min, 100 * g.R50max, alpha=0.2, color="C1")
    ax[0].axhline(85, color="gray", ls=":", lw=1)
    ax[0].text(0.05, 86.5, "niveau sur les sources d'origine", fontsize=8, color="gray")
    ax[0].set_xticks(x, [str(n) for n in g.n_images])
    ax[0].set_xlabel("images annotées de la nouvelle station")
    ax[0].set_ylabel("défauts trouvés sur 100")
    ax[0].set_ylim(0, 100)
    ax[0].legend(fontsize=8, loc="lower right")
    ax[0].set_title("Défauts trouvés (16 dessins de test)")
    ax[1].bar(x, g.FP, color="C3")
    ax[1].set_xticks(x, [str(n) for n in g.n_images])
    ax[1].set_xlabel("images annotées de la nouvelle station")
    ax[1].set_ylabel("fausses alarmes par image")
    ax[1].set_title("Fausses alarmes")
    fig.tight_layout()
    fig.savefig(OUT / "fig25_adaptation_courbe.png", dpi=130)


if __name__ == "__main__":
    main()
