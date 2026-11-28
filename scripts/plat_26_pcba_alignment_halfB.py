"""Straightening (D-P25) measured on UNSEEN VisA photos: half B of pcb1..pcb4 (396 images, never used to build the
banks nor to choose the thresholds), with the DEPLOYED models and code (ONNX + numpy banks, PcbaAnomalyAnalyzer).

Images: colab/NB12_visa_moitie_B.ipynb (CPU Colab) -> visa_moitie_B.zip (original VisA JPEGs, CC BY 4.0).
Library: the 4 reference photos (models/pcba/pcbX/reference.jpg). Each half-B photo is analysed
  * as photographed ("station")      - checks that the deployed policy keeps the measured behaviour
  * once reframed at random ("recadrée", seeded): rotation U(-30°, 30°) plus 90/180/270° one time in four,
    scale U(0.75, 1.15), brightness U(0.8, 1.2), mirrored borders (no perspective: a synthetic reframing)
and each version without and with straightening. Reported: product recognised, recall and false-alarm rate at the
deployed thresholds (chosen on half A), I-AUROC on the judged photos.

Run: ./.venv/Scripts/python.exe -I scripts/plat_26_pcba_alignment_halfB.py --zip "%USERPROFILE%/Downloads/visa_moitie_B.zip"
(≈ 80 min on the 2-core CPU; re-running resumes from data/raw/visa_moitie_B/progress_alignment_halfB.jsonl).
Output: reports/platform/pcba/alignment_halfB.json
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np

from pcbdet.common.paths import ROOT
from pcbdet.service.identify import BoardLibrary
from pcbdet.service.pcba import PcbaAnomalyAnalyzer

PRODUCTS = ["pcb1", "pcb2", "pcb3", "pcb4"]
DEST = ROOT / "data/raw/visa_moitie_B"


def reframe(img: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, dict]:
    deg = float(rng.uniform(-30, 30)) + (float(rng.choice([90, 180, 270])) if rng.random() < 0.25 else 0.0)
    sc, br = float(rng.uniform(0.75, 1.15)), float(rng.uniform(0.8, 1.2))
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), deg, sc)
    c, s = abs(M[0, 0]), abs(M[0, 1])
    W, H = max(int(np.ceil(h * s + w * c)), w), max(int(np.ceil(h * c + w * s)), h)
    M[0, 2] += W / 2 - w / 2
    M[1, 2] += H / 2 - h / 2
    out = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    return cv2.convertScaleAbs(out, alpha=br), {"rotation": round(deg, 1), "scale": round(sc, 3), "brightness": round(br, 3)}


def auroc(scores: list[float], labels: list[int]) -> float | None:
    s, y = np.asarray(scores, float), np.asarray(labels, int)
    if len(set(y)) < 2:
        return None
    order = np.argsort(s)
    ranks = np.empty(len(s))
    ranks[order] = np.arange(1, len(s) + 1)
    for v in np.unique(s):                      # average ranks for ties
        k = s == v
        ranks[k] = ranks[k].mean()
    n1 = y.sum()
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1)))


def summarise(rows: list[dict], variant: str, mode: str, product: str | None = None) -> dict:
    sel = [r for r in rows if r["variant"] == variant and (product is None or r["product"] == product)]
    an = [r for r in sel if r["label"] == "anomaly"]
    no = [r for r in sel if r["label"] == "normal"]
    ok = lambda r: r[mode]["status"] == "ok" and r[mode]["product"] == r["product"]
    judged = [r for r in sel if ok(r)]
    return {"n": len(sel), "n_anomaly": len(an), "n_normal": len(no),
            "judged": len(judged), "unknown": sum(r[mode]["status"] != "ok" for r in sel),
            "wrong_product": sum(r[mode]["status"] == "ok" and r[mode]["product"] != r["product"] for r in sel),
            "recall": round(sum(ok(r) and r[mode]["anomalous"] for r in an) / max(len(an), 1), 4),
            "false_alarm_rate": round(sum(ok(r) and r[mode]["anomalous"] for r in no) / max(len(no), 1), 4),
            "normal_conforme_rate": round(sum(ok(r) and not r[mode]["anomalous"] for r in no) / max(len(no), 1), 4),
            "I_AUROC_judged": None if not judged else
            (lambda v: None if v is None else round(v, 4))(auroc([r[mode]["ratio"] for r in judged], [int(r["label"] == "anomaly") for r in judged])),
            "aligned": sum(bool(r[mode].get("aligned")) for r in sel)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default=str(Path.home() / "Downloads/visa_moitie_B.zip"))
    ap.add_argument("--limit", type=int, default=0, help="debug: images per product and label")
    a = ap.parse_args()
    if not (DEST / "items.json").exists():
        with zipfile.ZipFile(a.zip) as z:
            for n in z.namelist():                     # only the expected layout: <pcbX>/<label>/<file>.JPG, items.json
                parts = n.split("/")
                if n == "items.json" or (len(parts) == 3 and parts[0] in PRODUCTS and parts[1] in ("normal", "anomaly")
                                         and parts[2].upper().endswith(".JPG") and ".." not in n):
                    (DEST / n).parent.mkdir(parents=True, exist_ok=True)
                    (DEST / n).write_bytes(z.read(n))
    items = json.loads((DEST / "items.json").read_text())
    an = PcbaAnomalyAnalyzer()
    if not an.available:
        sys.exit("PCBA models absent")
    lib = BoardLibrary(Path(tempfile.mkdtemp(prefix="pcba_halfB_")) / "boards")
    for p in PRODUCTS:
        lib.add(cv2.imread(str(ROOT / f"models/pcba/{p}/reference.jpg")), f"VisA {p}", board_type="assembled")
    rng = np.random.default_rng(2611)
    # resumable: each finished image is appended to a progress file (not for --limit debug runs); on restart the
    # finished images are reloaded and skipped, the reframing draws are still made so the random sequence is unchanged
    progress = DEST / "progress_alignment_halfB.jsonl"
    done: dict[str, list[dict]] = {}
    if not a.limit and progress.exists():
        for line in progress.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done.setdefault(r["file"], []).append(r)
        done = {f: rs for f, rs in done.items() if len(rs) == 2}
        print(f"reprise : {len(done)} images déjà faites", flush=True)
    rows, t0, seen = [], time.perf_counter(), {}
    for rel, cat, label in items:
        k = (cat, label)
        seen[k] = seen.get(k, 0) + 1
        if a.limit and seen[k] > a.limit:
            continue
        img = cv2.imread(str(DEST / cat / label / Path(rel).name))
        assert img is not None, rel
        tr, params = reframe(img, rng)
        key = f"{cat}/{label}/{Path(rel).name}"
        if key in done:
            rows.extend(done[key])
            continue
        for variant, im in (("station", img), ("recadrée", tr)):
            idf = lib.identify(im)
            b = idf.get("identified")
            align = None
            if b and b.get("affine_to_reference") is not None:
                align = {"affine": b["affine_to_reference"], "size": lib.get(b["id"])["size"], "board": b["name"]}
            row = {"file": f"{cat}/{label}/{Path(rel).name}", "product": cat, "label": label, "variant": variant,
                   "reframing": params if variant == "recadrée" else None,
                   "identified": b["name"].split()[-1] if b else None, "inliers": (b or {}).get("inliers")}
            for mode, al in (("without_alignment", None), ("with_alignment", align)):
                r = an(im, align=al)
                row[mode] = {"status": r["status"], "product": r.get("product"), "score": r.get("score"),
                             "threshold": r.get("threshold"), "ratio": r.get("ratio"), "anomalous": r.get("anomalous"),
                             "aligned": bool((r.get("alignment") or {}).get("applied")),
                             "why": (r.get("alignment") or {}).get("why")}
            rows.append(row)
        if not a.limit:
            with progress.open("a", encoding="utf-8") as fh:
                for r in rows[-2:]:
                    fh.write(json.dumps(r, ensure_ascii=False, default=float) + "\n")
        n = len(rows) // 2
        if n % 20 == 0:
            print(f"{n}/{len(items)} images, {time.perf_counter() - t0:.0f} s", flush=True)
    res = {"note": "VisA moitié B (jamais utilisée pour les banques ni les seuils), modèles déployés (ONNX + banques 1 %), "
                   "seuils déployés (choisis sur la moitié A). 'recadrée' = recadrage synthétique tiré au hasard (graine 2611).",
           "reference_colab_half_B_P01": {"recall": 0.83, "false_alarm_rate": 0.075, "I_AUROC": 0.963,
                                          "note": "mesuré sur Colab (PyTorch, images 256 px), sans reconnaissance du produit"},
           "summary": {v: {m: summarise(rows, v, m) for m in ("without_alignment", "with_alignment")} for v in ("station", "recadrée")},
           "per_product": {p: {v: {m: summarise(rows, v, m, p) for m in ("without_alignment", "with_alignment")}
                               for v in ("station", "recadrée")} for p in PRODUCTS},
           "identified": {v: sum(1 for r in rows if r["variant"] == v and r["identified"] == r["product"]) for v in ("station", "recadrée")},
           "n_images": len(rows) // 2, "time_s_last_session": round(time.perf_counter() - t0, 1),
           "resumed_images": len(done), "rows": rows}
    out = ROOT / "reports/platform/pcba/alignment_halfB.json"
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("summary", "identified", "n_images", "time_s_last_session")}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
