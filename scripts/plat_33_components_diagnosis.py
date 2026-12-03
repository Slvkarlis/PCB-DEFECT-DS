"""Where does the component COUNTING error come from? (C04, CPU only, root-cause study before any new training)

Stage 1 (--predict): run the installed detector (ONNX, platform pre/post-processing) once on the validation and
test images at a very low threshold (0.01) and cache every box: reports/platform/components_diag/preds_<split>_<model>.json
(resumable: ~5 min for validation, ~9 min for test on the 2-core CPU).

Stage 2 (default): analyse the cache. All choices are made on VALIDATION; test is only reported.
  1. decomposition of the counting error at the deployed threshold (0.20):
     - type-blind error (count all parts, whatever their type) vs per-type error -> share due to the TYPE;
     - each annotated part: found with the right type / found with another type / missed (IoU >= 0.5);
     - each detection: correct / wrong type / unmatched (no annotation: false alarm OR unannotated real part);
  2. misses by part size (side in the 640 px image);
  3. confusion between types (matched pairs);
  4. "what if" bounds: perfect type for every matched detection, per-type thresholds, expected count
     (sum of calibrated scores), resistor + capacitor counted together;
  5. a sheet of the most confident unmatched detections, to check by eye whether they are real parts
     (RF100 labels are known to be incomplete): reports/platform/components_diag/unmatched_val.jpg

Run: ./.venv/Scripts/python.exe -I scripts/plat_33_components_diagnosis.py --predict
     ./.venv/Scripts/python.exe -I scripts/plat_33_components_diagnosis.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from collections import Counter, defaultdict

import cv2
import numpy as np

from pcbdet.common.paths import PROCESSED, REPORTS
from pcbdet.service.components import MODEL, ComponentAnalyzer, canonical

DATA = PROCESSED / "components_rf100"
OUT = REPORTS / "platform/components_diag"
SPLITS = {"val": "validation", "test": "test"}
LOW_CONF = 0.01


def names_from_yaml() -> list[str]:
    lines = (DATA / "data.yaml").read_text(encoding="utf-8").split("names:")[1].strip().splitlines()
    return [l.split(":", 1)[1].strip() for l in lines if ":" in l]


def ground_truth(stem: str, split: str, names: list[str], w: int, h: int) -> list[dict]:
    out = []
    for l in (DATA / "labels" / split / f"{stem}.txt").read_text(encoding="utf-8").splitlines():
        if l.strip():
            c, x, y, bw, bh = l.split()
            x, y, bw, bh = float(x) * w, float(y) * h, float(bw) * w, float(bh) * h
            out.append({"class": canonical(names[int(c)]), "box": [x - bw / 2, y - bh / 2, x + bw / 2, y + bh / 2]})
    return out


def cache(key: str, source: str):
    return OUT / f"preds_{key}_{source}.json"


def installed_source() -> str:
    return json.loads(MODEL.with_suffix(".json").read_text(encoding="utf-8"))["source"]


def load(key: str, source: str) -> dict:
    return json.loads(cache(key, source).read_text(encoding="utf-8"))["images"]


def predict(model=MODEL) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ca = ComponentAnalyzer(model)
    assert ca.available
    ca.max_det = 3000                                      # low threshold: keep everything for the analysis
    names = names_from_yaml()
    for key, split in SPLITS.items():
        f = cache(key, ca.meta["source"])
        done = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {"model": ca.meta.get("source"), "images": {}}
        assert done["model"] == ca.meta.get("source"), "cache made with another model"
        imgs = sorted((DATA / "images" / split).glob("*.jpg"))
        t0 = time.perf_counter()
        for i, p in enumerate(imgs):
            if p.stem in done["images"]:
                continue
            img = cv2.imread(str(p))
            h, w = img.shape[:2]
            r = ca(img, conf=LOW_CONF)
            done["images"][p.stem] = {"w": w, "h": h, "gt": ground_truth(p.stem, split, names, w, h),
                                      "pred": [{"class": it["class"], "score": it["score"], "box": it["box"]} for it in r["items"]]}
            f.write_text(json.dumps(done), encoding="utf-8")   # resumable
            print(f"{key} {i + 1}/{len(imgs)} {time.perf_counter() - t0:.0f} s", flush=True)


# ---------------------------------------------------------------- analysis
def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def match(gt: list[dict], pr: list[dict], thr: float = 0.5) -> tuple[dict, dict]:
    """Greedy type-blind matching by score: gt index -> pred index."""
    G = np.array([g["box"] for g in gt]) if gt else np.zeros((0, 4))
    P = np.array([p["box"] for p in pr]) if pr else np.zeros((0, 4))
    M = iou_matrix(P, G)
    g2p, p2g = {}, {}
    for pi in np.argsort([-p["score"] for p in pr]):
        if not M.shape[1]:
            break
        row = M[pi].copy()
        row[list(g2p)] = -1
        gi = int(row.argmax())
        if row[gi] >= thr:
            g2p[gi], p2g[int(pi)] = int(pi), gi
    return g2p, p2g


def count_error(images: dict, counter) -> float:
    """Σ |counted − annotated| / Σ annotated, per image and per key; counter(image) -> (pred Counter, gt Counter)."""
    num = den = 0.0
    for im in images.values():
        p, g = counter(im)
        num += sum(abs(p.get(k, 0) - g.get(k, 0)) for k in set(p) | set(g))
        den += sum(g.values())
    return num / den


def at(im: dict, thr) -> list[dict]:
    t = (lambda c: thr.get(c, 0.2)) if isinstance(thr, dict) else (lambda c: thr)
    return [p for p in im["pred"] if p["score"] >= t(p["class"])]


def analyse(images: dict, thr: float, per_class_thr: dict | None = None) -> dict:
    res = {}
    std = lambda im: (Counter(p["class"] for p in at(im, thr)), Counter(g["class"] for g in im["gt"]))
    blind = lambda im: (Counter({"part": len(at(im, thr))}), Counter({"part": len(im["gt"])}))
    res["count_error"] = count_error(images, std)
    res["count_error_type_blind"] = count_error(images, blind)
    # outcomes
    gt_out, pr_out, sizes_found, sizes_missed = Counter(), Counter(), [], []
    conf = defaultdict(Counter)
    for im in images.values():
        pr = at(im, thr)
        g2p, p2g = match(im["gt"], pr)
        for gi, g in enumerate(im["gt"]):
            side = float(np.sqrt(max(g["box"][2] - g["box"][0], 0) * max(g["box"][3] - g["box"][1], 0)))
            if gi in g2p:
                pc = pr[g2p[gi]]["class"]
                gt_out["found_right_type" if pc == g["class"] else "found_wrong_type"] += 1
                conf[g["class"]][pc] += 1
                sizes_found.append(side)
            else:
                gt_out["missed"] += 1
                sizes_missed.append(side)
        for pi, p in enumerate(pr):
            if pi in p2g:
                pr_out["correct" if im["gt"][p2g[pi]]["class"] == p["class"] else "wrong_type"] += 1
            else:
                pr_out["unmatched"] += 1
    res["annotated_parts"] = dict(gt_out)
    res["detections"] = dict(pr_out)
    bins = [0, 4, 6, 8, 12, 20, 40, 1e9]
    sf, sm = np.array(sizes_found), np.array(sizes_missed)
    res["miss_rate_by_side_px"] = {f"{bins[i]:g}-{bins[i + 1]:g}" if bins[i + 1] < 1e9 else f">{bins[i]:g}":
                                   {"n": int(((sf >= bins[i]) & (sf < bins[i + 1])).sum() + ((sm >= bins[i]) & (sm < bins[i + 1])).sum()),
                                    "missed": round(float(((sm >= bins[i]) & (sm < bins[i + 1])).sum()
                                                          / max(1, ((sf >= bins[i]) & (sf < bins[i + 1])).sum() + ((sm >= bins[i]) & (sm < bins[i + 1])).sum())), 3)}
                                   for i in range(len(bins) - 1)}
    res["confusion_annotated_to_detected"] = {k: dict(v.most_common(4)) for k, v in sorted(conf.items(), key=lambda kv: -sum(kv[1].values()))}

    # what-if 1: every matched detection gets the annotated type (perfect typing, same detections)
    def perfect_type(im):
        pr = at(im, thr)
        g2p, p2g = match(im["gt"], pr)
        cls = [im["gt"][p2g[i]]["class"] if i in p2g else p["class"] for i, p in enumerate(pr)]
        return Counter(cls), Counter(g["class"] for g in im["gt"])
    res["whatif_perfect_type"] = count_error(images, perfect_type)
    # what-if 2: resistor + capacitor counted as one "small passive" type
    rc = lambda c: "passive_RC" if c in ("resistor", "capacitor") else c
    res["whatif_R_plus_C"] = count_error(images, lambda im: (Counter(rc(p["class"]) for p in at(im, thr)),
                                                             Counter(rc(g["class"]) for g in im["gt"])))
    if per_class_thr:
        res["per_class_thr"] = count_error(images, lambda im: (Counter(p["class"] for p in at(im, per_class_thr)),
                                                               Counter(g["class"] for g in im["gt"])))
    return res


def choose_per_class_thr(images: dict, min_gt: int = 30) -> dict:
    """Per type, the threshold that minimises that type's Σ|count − annotated| on these images; rare types keep 0.20."""
    gt_n = Counter(g["class"] for im in images.values() for g in im["gt"])
    grid = np.round(np.arange(0.05, 0.81, 0.025), 3)
    out = {}
    for c, n in gt_n.items():
        if n < min_gt:
            continue
        err = [sum(abs(sum(1 for p in im["pred"] if p["class"] == c and p["score"] >= t) - sum(1 for g in im["gt"] if g["class"] == c))
                   for im in images.values()) for t in grid]
        out[c] = float(grid[int(np.argmin(err))])
    return out


def unmatched_sheet(images: dict, thr: float, path, k: int = 60) -> None:
    rows = []
    for stem, im in images.items():
        pr = at(im, thr)
        _, p2g = match(im["gt"], pr, thr=0.3)               # generous: only clearly unannotated places
        rows += [(p["score"], stem, p) for i, p in enumerate(pr) if i not in p2g]
    rows.sort(key=lambda r: -r[0])
    tiles = []
    for s, stem, p in rows[:k]:
        img = cv2.imread(str(DATA / "images/validation" / f"{stem}.jpg"))
        x1, y1, x2, y2 = p["box"]
        cx, cy, half = (x1 + x2) / 2, (y1 + y2) / 2, max(12, 1.5 * max(x2 - x1, y2 - y1))
        a, b = int(max(0, cx - half)), int(max(0, cy - half))
        crop = img[b:int(cy + half), a:int(cx + half)].copy()
        cv2.rectangle(crop, (int(x1 - a), int(y1 - b)), (int(x2 - a), int(y2 - b)), (0, 140, 255), 1)
        crop = cv2.resize(crop, (128, 128), interpolation=cv2.INTER_NEAREST)
        cv2.putText(crop, f"{p['class'][:10]} {s:.2f}", (2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 255), 1)
        tiles.append(crop)
    while len(tiles) % 10:
        tiles.append(np.zeros((128, 128, 3), np.uint8))
    sheet = np.vstack([np.hstack(tiles[i:i + 10]) for i in range(0, len(tiles), 10)])
    cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])


# ---------------------------------------------------------------- step A: clean evaluation set (no new model)
RN_MIN = 20          # an image whose "resistor network" boxes are >= 20 and outnumber its resistors used the
                     # wrong name for ALL its resistors (same picture, same boxes, other name in its duplicate copy)


def rn_swapped(gt: list[dict]) -> bool:
    c = Counter(g["class"] for g in gt)
    return c["resistor_network"] >= RN_MIN and c["resistor_network"] > c["resistor"]


def fix_rn(gt: list[dict]) -> list[dict]:
    if not rn_swapped(gt):
        return gt
    return [dict(g, **{"class": "resistor"}) if g["class"] == "resistor_network" else g for g in gt]


def distinct_boards(images: dict, split: str) -> list[str]:
    """Every validation/test picture is in the split twice (RF100 export); keep the first copy of each board."""
    def h(stem):
        g = cv2.resize(cv2.imread(str(DATA / "images" / split / f"{stem}.jpg"), 0), (16, 16), interpolation=cv2.INTER_AREA).astype(float).ravel()
        return (g - g.mean()) / (g.std() + 1e-6)
    keep, H = [], []
    for stem in sorted(images):
        v = h(stem)
        if all(float(np.mean(v * u)) <= 0.99 for u in H):
            keep.append(stem); H.append(v)
    return keep


def bootstrap_ci(images: dict, counter, n: int = 2000, seed: int = 0) -> list[float]:
    """95 % interval of the counting error when the BOARDS are resampled (how much 21 boards can say)."""
    rng = np.random.default_rng(seed)
    per = []
    for im in images.values():
        p, g = counter(im)
        per.append((sum(abs(p.get(k, 0) - g.get(k, 0)) for k in set(p) | set(g)), sum(g.values())))
    per = np.array(per, float)
    vals = [per[idx, 0].sum() / per[idx, 1].sum() for idx in (rng.integers(0, len(per), len(per)) for _ in range(n))]
    return [round(float(np.quantile(vals, 0.025)), 4), round(float(np.quantile(vals, 0.975)), 4)]


def step_a(source: str) -> dict:
    out = {"model": source}
    for key, split in SPLITS.items():
        ims = load(key, source)
        keep = distinct_boards(ims, split)
        dedup = {k: ims[k] for k in keep}
        fixed = {k: dict(v, gt=fix_rn(v["gt"])) for k, v in dedup.items()}
        std = lambda im: (Counter(p["class"] for p in at(im, 0.2)), Counter(g["class"] for g in im["gt"]))
        per_type = lambda imgs: {c: round(sum(abs(sum(1 for p in at(im, 0.2) if p["class"] == c) - sum(1 for g in im["gt"] if g["class"] == c))
                                              for im in imgs.values()) / max(1, sum(1 for im in imgs.values() for g in im["gt"] if g["class"] == c)), 3)
                                 for c in ("resistor", "resistor_network", "capacitor", "ic")}
        out[key] = {
            "images": len(ims), "distinct_boards": len(keep),
            "boards_with_resistors_named_network": [k for k in keep if rn_swapped(dedup[k]["gt"])],
            "count_error_as_published": round(count_error(ims, std), 4),
            "count_error_distinct_boards": round(count_error(dedup, std), 4),
            "count_error_distinct_boards_fixed_names": round(count_error(fixed, std), 4),
            "ci95_fixed": bootstrap_ci(fixed, std),
            "per_type_published": per_type(dedup), "per_type_fixed": per_type(fixed),
        }
    return out


# ---------------------------------------------------------------- comparing models on the clean evaluation set
def clean_set(key: str, source: str) -> dict:
    ims = load(key, source)
    return {k: dict(ims[k], gt=fix_rn(ims[k]["gt"])) for k in distinct_boards(ims, SPLITS[key])}


def per_image_terms(images: dict, thr) -> np.ndarray:
    rows = []
    for k in sorted(images):
        im = images[k]
        p, g = Counter(x["class"] for x in at(im, thr)), Counter(x["class"] for x in im["gt"])
        rows.append((sum(abs(p.get(c, 0) - g.get(c, 0)) for c in set(p) | set(g)), sum(g.values())))
    return np.array(rows, float)


def global_thr(images: dict) -> float:
    grid = np.round(np.arange(0.10, 0.71, 0.05), 2)
    return float(grid[int(np.argmin([per_image_terms(images, t)[:, 0].sum() for t in grid]))])


def evaluate(source: str) -> dict:
    """Thresholds chosen on the clean validation set, test read with them. Global threshold and per-type (step D)."""
    val, test = clean_set("val", source), clean_set("test", source)
    g = global_thr(val)
    pc = choose_per_class_thr(val)
    pcd = {**{c: g for c in {x["class"] for im in val.values() for x in im["gt"]}}, **pc}
    res = {"model": source, "global_threshold_val": g, "per_type_thresholds_val": pc}
    for name, thr in (("global", g), ("per_type", pcd)):
        for key, ims in (("val", val), ("test", test)):
            T = per_image_terms(ims, thr)
            res[f"{key}_{name}"] = round(float(T[:, 0].sum() / T[:, 1].sum()), 4)
    return res


def paired_difference(a: str, b: str, n: int = 4000, seed: int = 0) -> dict:
    """Test error of model b minus model a on the SAME boards, each with its own validation-chosen global threshold;
    95 % interval by resampling boards (the two models see the same resampled boards)."""
    rng = np.random.default_rng(seed)
    out = {}
    for key in ("val", "test"):
        A = per_image_terms(clean_set(key, a), global_thr(clean_set("val", a)))
        B = per_image_terms(clean_set(key, b), global_thr(clean_set("val", b)))
        d = []
        for _ in range(n):
            i = rng.integers(0, len(A), len(A))
            d.append(B[i, 0].sum() / B[i, 1].sum() - A[i, 0].sum() / A[i, 1].sum())
        out[key] = {"difference": round(float(B[:, 0].sum() / B[:, 1].sum() - A[:, 0].sum() / A[:, 1].sum()), 4),
                    "ci95": [round(float(np.quantile(d, 0.025)), 4), round(float(np.quantile(d, 0.975)), 4)]}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--predict", action="store_true")
    ap.add_argument("--step-a", action="store_true", help="clean evaluation set: distinct boards, corrected names")
    ap.add_argument("--model", default=str(MODEL), help="ONNX to cache predictions for (--predict)")
    ap.add_argument("--compare", nargs="+", help="model sources (cached): clean evaluation + step D, paired difference vs the first")
    a = ap.parse_args()
    if a.predict:
        predict(Path(a.model))
        return
    if a.compare:
        r = {"models": {s: evaluate(s) for s in a.compare}}
        r["paired_vs_" + a.compare[0]] = {s: paired_difference(a.compare[0], s) for s in a.compare[1:]}
        (OUT / "compare.json").write_text(json.dumps(r, indent=1, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(r, indent=1, ensure_ascii=False))
        return
    if a.step_a:
        r = step_a(installed_source())
        (OUT / "step_a_clean_eval.json").write_text(json.dumps(r, indent=1, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(r, indent=1, ensure_ascii=False))
        return
    src = installed_source()
    val = {"model": src, "images": load("val", src)}
    test = {"model": src, "images": load("test", src)}
    thr = 0.2
    pct = choose_per_class_thr(val["images"])
    res = {"model": val["model"], "deployed_threshold": thr, "per_class_thresholds_chosen_on_val": pct,
           "validation": analyse(val["images"], thr, pct), "test": analyse(test["images"], thr, pct)}
    (OUT / "diagnosis.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    unmatched_sheet(val["images"], thr, OUT / "unmatched_val.jpg")
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
