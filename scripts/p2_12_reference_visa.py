"""Part 2, step 12: golden-reference comparison on VisA pcb1..pcb4 (experiment E120).

A. Anomaly maps: golden = median of N aligned normal TRAIN images, spread = per-pixel MAD.
   map = |aligned test - golden| / (spread + eps). Same metrics as PatchCore (I-AUROC, P-AUROC, PRO)
   on the official test set and on half B; maps saved (256x256) for the fusion step.
B. Component checks (missing / shifted / rotated 180 deg) on regions of interest found on the golden
   image. Evaluated (1) on SYNTHETIC manipulations of normal half-B images (ground truth known),
   (2) on real VisA anomalies of type missing / wrong place / extra (does a flagged ROI touch the mask?).
"""
from __future__ import annotations

import argparse
import json
import random
import time

import cv2
import numpy as np

from pcbdet.anomaly import metrics as M
from pcbdet.common.io import read_yaml
from pcbdet.common.paths import CONFIGS, EXPERIMENTS, INTERIM, ROOT, ensure_dir
from pcbdet.data.records import load_records
from pcbdet.reference.compare import anomaly_map, build_golden, check_components, component_rois

OUT = ensure_dir(EXPERIMENTS / "E120_reference_visa")
MAP_SIZE = 256
WORK = 1024  # golden/test images are processed at this max side (speed); maps resized to 256 for metrics


def load(r, work=WORK):
    im = cv2.imread(str(r.abspath), cv2.IMREAD_COLOR)
    s = work / max(im.shape[:2])
    return cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), s


def load_mask(r, shape_hw):
    if not r.meta.get("mask"):
        return np.zeros(shape_hw, np.uint8)
    m = cv2.imread(str(ROOT / r.meta["mask"]), cv2.IMREAD_GRAYSCALE)
    return cv2.resize((m > 0).astype(np.uint8), (shape_hw[1], shape_hw[0]), interpolation=cv2.INTER_NEAREST)


def synth(img: np.ndarray, roi, kind: str, rng: random.Random, board_color) -> np.ndarray:
    """Create a controlled defect on an aligned image: remove / shift / rotate the component in roi."""
    x1, y1, x2, y2 = roi
    out = img.copy()
    patch = img[y1:y2, x1:x2].copy()
    if kind == "missing":
        out[y1:y2, x1:x2] = board_color
    elif kind == "shifted":
        dx, dy = rng.choice([-1, 1]) * rng.randint(8, 16), rng.choice([-1, 1]) * rng.randint(8, 16)
        out[y1:y2, x1:x2] = board_color
        H, W = img.shape[:2]
        nx1, ny1 = min(max(0, x1 + dx), W - (x2 - x1)), min(max(0, y1 + dy), H - (y2 - y1))
        out[ny1:ny1 + (y2 - y1), nx1:nx1 + (x2 - x1)] = patch
    elif kind == "rotated":
        out[y1:y2, x1:x2] = np.rot90(patch, 2)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cats", default="pcb1,pcb2,pcb3,pcb4")
    ap.add_argument("--n-golden", type=int, default=25)
    a = ap.parse_args()
    recs_all = load_records(INTERIM / "records_visa.jsonl")
    summary = {}
    for cat in a.cats.split(","):
        t0 = time.time()
        recs = [r for r in recs_all if r.meta["category"] == cat]
        train = sorted([r for r in recs if r.split == "train"], key=lambda r: r.image_id)
        rng = random.Random(0)
        gold_imgs = [load(r)[0] for r in rng.sample(train, a.n_golden)]
        golden = build_golden(gold_imgs, ref_index=0)
        cv2.imwrite(str(OUT / f"{cat}_golden.jpg"), golden.image)
        cv2.imwrite(str(OUT / f"{cat}_spread.jpg"), cv2.applyColorMap(np.clip(golden.spread * 8, 0, 255).astype(np.uint8), cv2.COLORMAP_JET))
        H, W = golden.image.shape[:2]
        test = [r for r in recs if r.split in ("test_a", "test_b")]
        scores, maps, masks, labels, halves, eccs = [], [], [], [], [], []
        for r in test:
            img, s = load(r)
            m, aligned, reg = anomaly_map(img, golden)
            # bring the map back into the TEST image frame (M maps test -> golden), so that maps of all
            # methods and the GT masks share the same coordinates
            m_img = cv2.warpAffine(m, reg.M, (img.shape[1], img.shape[0]), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                   borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            gm = load_mask(r, img.shape[:2])
            scores.append(float(np.percentile(m, 99.99)))
            maps.append(cv2.resize(m_img, (MAP_SIZE, MAP_SIZE), interpolation=cv2.INTER_AREA))
            masks.append(cv2.resize(gm, (MAP_SIZE, MAP_SIZE), interpolation=cv2.INTER_NEAREST))
            labels.append(1 if r.meta["label"] == "anomaly" else 0)
            halves.append(r.split)
            eccs.append(reg.ecc)
        scores, labels, halves = np.array(scores), np.array(labels), np.array(halves)
        b = halves == "test_b"
        res = {"official_test": dict(I_AUROC=M.image_auroc(scores, labels), P_AUROC=M.pixel_auroc(maps, masks), PRO=M.pro_auc(maps, masks)),
               "half_B": dict(I_AUROC=M.image_auroc(scores[b], labels[b]), P_AUROC=M.pixel_auroc([x for x, k in zip(maps, b) if k], [x for x, k in zip(masks, b) if k]),
                              PRO=M.pro_auc([x for x, k in zip(maps, b) if k], [x for x, k in zip(masks, b) if k])),
               "ecc_median": float(np.nanmedian(eccs)), "ecc_p05": float(np.nanpercentile(eccs, 5))}
        np.savez_compressed(OUT / f"{cat}_outputs.npz", image_ids=np.array([r.image_id for r in test]), scores=scores,
                            maps=np.stack(maps).astype(np.float16), labels=labels, halves=halves)
        # ---- B. component checks
        manual = read_yaml(CONFIGS / 'reference_rois.yaml')
        rois = [tuple(v) for v in manual[cat].values()] if cat in manual else component_rois(golden)
        vis = golden.image.copy()
        for (x1, y1, x2, y2) in rois:
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 255), 2)
        cv2.imwrite(str(OUT / f"{cat}_rois.jpg"), vis)
        board_color = np.median(golden.image.reshape(-1, 3), 0).astype(np.uint8)
        normal_b = [r for r in test if r.split == "test_b" and r.meta["label"] == "normal"]
        conf = {k: {"ok": 0, "missing": 0, "shifted": 0, "rotated": 0} for k in ("none", "missing", "shifted", "rotated")}
        rng = random.Random(1)
        for r in normal_b[:30]:
            img, _ = load(r)
            _, aligned, _ = anomaly_map(img, golden)
            for kind in ("none", "missing", "shifted", "rotated"):
                if not rois:
                    break
                roi = rng.choice(rois)
                im2 = aligned if kind == "none" else synth(aligned, roi, kind, rng, board_color)
                chk = {c.roi: c for c in check_components(im2, golden, rois)}
                v = chk[roi].verdict if roi in chk else "ok"
                conf[kind][v] += 1
        # real anomalies of component type: is any flagged ROI overlapping the defect mask?
        comp_types = {"missing", "wrong place", "extra", "bent"}
        hits, n_real = 0, 0
        for r in test:
            if r.meta["label"] != "anomaly" or not (set(r.meta["types"]) & comp_types):
                continue
            img, _ = load(r)
            _, aligned, reg = anomaly_map(img, golden)
            gm = cv2.warpAffine(load_mask(r, img.shape[:2]), reg.M, (W, H), flags=cv2.INTER_NEAREST)
            flagged = [c.roi for c in check_components(aligned, golden, rois) if c.verdict != "ok"]
            n_real += 1
            hits += int(any(gm[y1:y2, x1:x2].any() for (x1, y1, x2, y2) in flagged))
        res["components"] = {"n_rois": len(rois), "synthetic_confusion": conf,
                             "real_component_anomalies": n_real, "real_hits": hits}
        res["seconds"] = round(time.time() - t0, 1)
        summary[cat] = res
        print(cat, json.dumps(res), flush=True)
    prev = json.loads((OUT / "summary.json").read_text(encoding="utf-8")) if (OUT / "summary.json").exists() else {}
    prev.update(summary)
    cats_all = [c for c in ("pcb1", "pcb2", "pcb3", "pcb4") if c in prev]
    for key in ("official_test", "half_B"):
        prev[f"mean_{key}"] = {m: float(np.mean([prev[c][key][m] for c in cats_all])) for m in ("I_AUROC", "P_AUROC", "PRO")}
    summary = prev
    (OUT / "summary.json").write_text(json.dumps(prev, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k.startswith("mean")}, indent=1))


if __name__ == "__main__":
    main()
