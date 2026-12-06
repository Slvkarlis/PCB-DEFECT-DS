"""Result figures for the course / report (Part 1), from CACHED predictions (no inference here).

fig20_pr_curves_e000_e000b.png  precision-recall curves (class-agnostic, IoU 0.5) on PKU test boards
fig21_missed_then_found.png     defects missed by the first-attempt pipeline (E000, whole image 640 px)
                                and found by the tiled pipeline (E000b, same model size, same boards)
Usage: ./.venv/Scripts/python.exe -I scripts/make_figures_p1_results.py [--a E000:test_whole_imgsz640 --b E000b:test_tiled_f0.5_pku_mr0.8]
"""
from __future__ import annotations

import argparse

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pcbdet.common.boxes import iou_matrix
from pcbdet.common.paths import EXPERIMENTS, ROOT, ensure_dir
from pcbdet.eval.detection import average_precision, build_table
from pcbdet.eval.runner import image_evals, load_split, predict_records
from pcbdet.viz.sheets import grid, imread_cached

OUT = ensure_dir(ROOT / "docs" / "cours" / "figures")


def pr_curve(ims, t_index=1):
    tab = build_table(ims, None, class_agnostic=True)
    o = np.argsort(-tab.pred_score)
    keep = ~tab.pred_ignore[o, t_index]
    tp = tab.pred_tp[o, t_index][keep]
    n_gt = int((~tab.gt_ignore).sum())
    ctp, cfp = np.cumsum(tp), np.cumsum(~tp)
    return ctp / max(n_gt, 1), ctp / np.maximum(ctp + cfp, 1), tab.pred_score[o][keep], average_precision(tab)[t_index]


def load(spec: str, recs, factor):
    exp_id, tag = spec.split(":")
    exp = sorted(EXPERIMENTS.glob(f"{exp_id}_*"))[0]
    preds = predict_records(None, recs, lambda r: 1.0, cache=exp / "preds" / (f"{tag}.jsonl" if "_pku" in tag else f"{tag}_pku.jsonl"))
    return image_evals(recs, preds, factor), preds


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="E000:test_whole_imgsz640")
    ap.add_argument("--b", default="E000b:test_tiled_f0.5_pku_mr0.8")  # corrected merge (D016)
    ap.add_argument("--conf", type=float, default=0.25)
    a = ap.parse_args()
    recs = load_split("test", ["pku"])
    ims_a, pa = load(a.a, recs, lambda r: 640 / max(r.width, r.height))
    ims_b, pb = load(a.b, recs, lambda r: 0.5)
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for ims, lab in ((ims_a, "1re tentative (E000) : photo entière → 640 px"), (ims_b, "tuiles (E000b) : photo ×0,5, tuiles 640 px")):
        r, p, s, ap_ = pr_curve(ims)
        ax.plot(r, p, lw=2, label=f"{lab}  (AP50 = {ap_:.3f})")
        k = np.searchsorted(-s, -a.conf)
        if 0 < k <= len(r):
            ax.plot(r[k - 1], p[k - 1], "o", ms=9, color=ax.lines[-1].get_color())
    ax.set_xlabel("rappel (part des défauts trouvés, IoU ≥ 0,5)")
    ax.set_ylabel("précision (part des détections justes)")
    ax.set_title("Cartes PKU de test 06 et 11 — même modèle YOLO11n\n(point = seuil de confiance 0,25)")
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "fig20_pr_curves_e000_e000b.png", dpi=130)
    plt.close(fig)

    # gallery: missed by A at conf, found by B at conf (IoU >= 0.5 same class)
    tiles = []
    stats = {"missed_A": 0, "missed_A_found_B": 0, "missed_B": 0, "missed_B_found_A": 0, "n_gt": 0}
    for im_a, im_b, r in zip(ims_a, ims_b, recs):
        if len(im_a.gt_boxes) == 0:
            continue
        def found(im):
            k = im.pred_scores >= a.conf
            if not k.any():
                return np.zeros(len(im.gt_boxes), bool)
            iou = iou_matrix(im.gt_boxes, im.pred_boxes[k])
            same = im.gt_cls[:, None] == im.pred_cls[k][None, :]
            return ((iou >= 0.5) & same).any(1)
        fa, fb = found(im_a), found(im_b)
        stats["n_gt"] += len(fa)
        stats["missed_A"] += int((~fa).sum())
        stats["missed_B"] += int((~fb).sum())
        stats["missed_A_found_B"] += int((~fa & fb).sum())
        stats["missed_B_found_A"] += int((~fb & fa).sum())
        for g in np.where(~fa & fb)[0]:
            if len(tiles) >= 24:
                break
            img = imread_cached(r.abspath)
            b = im_a.gt_boxes[g]
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            s = max(b[2] - b[0], b[3] - b[1]) * 4
            x0, y0 = int(max(0, cx - s / 2)), int(max(0, cy - s / 2))
            crop = img[y0:int(y0 + s), x0:int(x0 + s)].copy()
            def draw(im, col, thick):
                k = im.pred_scores >= a.conf
                for pb_ in im.pred_boxes[k]:
                    if iou_matrix(pb_[None], np.array([[x0, y0, x0 + s, y0 + s]]))[0, 0] > 0:
                        cv2.rectangle(crop, (int(pb_[0] - x0), int(pb_[1] - y0)), (int(pb_[2] - x0), int(pb_[3] - y0)), col, thick)
            cv2.rectangle(crop, (int(b[0] - x0), int(b[1] - y0)), (int(b[2] - x0), int(b[3] - y0)), (0, 255, 0), 2)
            draw(im_a, (0, 0, 255), 2)
            draw(im_b, (255, 200, 0), 1)
            t = cv2.resize(crop, (180, 180), interpolation=cv2.INTER_AREA)
            cv2.putText(t, r.boxes[g].cls[:14], (3, 175), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(t)
    if tiles:
        g = grid(tiles, 6, "Defauts manques par E000 (photo 640 px) et trouves par E000b (tuiles). vert = verite, rouge = E000, bleu = E000b")
        cv2.imwrite(str(OUT / "fig21_missed_then_found.png"), g)
    print(stats)


if __name__ == "__main__":
    main()
