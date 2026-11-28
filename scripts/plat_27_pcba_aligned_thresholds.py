"""Thresholds for STRAIGHTENED photos, chosen on VisA half A, checked on half B — measured, NOT deployed.

Result (28/11, docs/PLATEFORME.md § 9.8): the false alarms go back to ≈ 5 %, but the recall of straightened pcb1 / pcb2
photos collapses (10-19 % on half B): straightened pcb1 / pcb2 photos barely separate normal from anomalous
(I-AUROC on straightened half-A photos 0.79 / 0.69, against 0.91 / 0.96 for pcb3 / pcb4), so no threshold fixes
them. The analyzer was left unchanged and --write was not used.

Why: the deployed thresholds were chosen on half A photos that were NOT straightened. A straightened photo
(interpolation, replicated borders, reference framing) scores higher on normal boards of pcb1 / pcb2, so after
straightening the false alarms were too high on half B (docs/PLATEFORME.md § 9.8). Same rule as the original
thresholds (scripts/plat_20_pcba_anomaly.py: 5 % of half-A normal images above), but computed on the half-A
normal photos that the deployed policy straightens.

Images: colab/NB13_visa_moitie_A.ipynb (CPU Colab) -> visa_moitie_A.zip (original VisA JPEGs, CC BY 4.0).
Protocol = scripts/plat_26_pcba_alignment_halfB.py (same library of 4 references, same deployed straightening policy):
each half-A photo as photographed ("station") and once reframed at random (seed 1611, half B used 2611).
Only the half-A scores choose the thresholds; half B is then re-scored from its saved scores
(reports/platform/pcba/alignment_halfB.json: the product match and the score do not depend on the threshold).

Run: ./.venv/Scripts/python.exe -I scripts/plat_27_pcba_aligned_thresholds.py [--write]
(≈ 40 min on the 2-core CPU, resumable). --write stores "threshold_aligned" in models/pcba/<product>/model.json.
Output: reports/platform/pcba/aligned_thresholds.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

from pcbdet.anomaly.metrics import threshold_for_fpr
from pcbdet.common.paths import ROOT
from pcbdet.service.identify import BoardLibrary
from pcbdet.service.pcba import PcbaAnomalyAnalyzer

_spec = importlib.util.spec_from_file_location("plat26", ROOT / "scripts/plat_26_pcba_alignment_halfB.py")
plat26 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(plat26)

PRODUCTS = plat26.PRODUCTS
DEST = ROOT / "data/raw/visa_moitie_A"
FPR = 0.05


def extract(zip_path: str) -> None:
    import zipfile
    if (DEST / "items.json").exists():
        return
    with zipfile.ZipFile(zip_path) as z:
        for n in z.namelist():                     # only the expected layout: <pcbX>/<label>/<file>.JPG, items.json
            parts = n.split("/")
            if n == "items.json" or (len(parts) == 3 and parts[0] in PRODUCTS and parts[1] in ("normal", "anomaly")
                                     and parts[2].upper().endswith(".JPG") and ".." not in n):
                (DEST / n).parent.mkdir(parents=True, exist_ok=True)
                (DEST / n).write_bytes(z.read(n))


def score_half_a(limit: int) -> list[dict]:
    items = json.loads((DEST / "items.json").read_text())
    an = PcbaAnomalyAnalyzer()
    if not an.available:
        sys.exit("PCBA models absent")
    lib = BoardLibrary(Path(tempfile.mkdtemp(prefix="pcba_halfA_")) / "boards")
    for p in PRODUCTS:
        lib.add(cv2.imread(str(ROOT / f"models/pcba/{p}/reference.jpg")), f"VisA {p}", board_type="assembled")
    rng = np.random.default_rng(1611)
    progress = DEST / "progress_aligned_thresholds.jsonl"
    done: dict[str, list[dict]] = {}
    if not limit and progress.exists():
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
        if limit and seen[k] > limit:
            continue
        img = cv2.imread(str(DEST / cat / label / Path(rel).name))
        assert img is not None, rel
        tr, params = plat26.reframe(img, rng)
        key = f"{cat}/{label}/{Path(rel).name}"
        if key in done:
            rows.extend(done[key])
            continue
        for variant, im in (("station", img), ("recadrée", tr)):
            b = lib.identify(im).get("identified")
            align = None
            if b and b.get("affine_to_reference") is not None:
                align = {"affine": b["affine_to_reference"], "size": lib.get(b["id"])["size"], "board": b["name"]}
            r = an(im, align=align)
            rows.append({"file": key, "product": cat, "label": label, "variant": variant,
                         "reframing": params if variant == "recadrée" else None,
                         "status": r["status"], "matched": r.get("product"), "score": r.get("score"),
                         "aligned": bool((r.get("alignment") or {}).get("applied"))})
        if not limit:
            with progress.open("a", encoding="utf-8") as fh:
                for r in rows[-2:]:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        n = len(rows) // 2
        if n % 20 == 0:
            print(f"{n}/{len(items)} images, {time.perf_counter() - t0:.0f} s", flush=True)
    return rows


def rescore_half_b(thr: dict, thr_al: dict) -> dict:
    """Half B, deployed straightening policy, from the saved scores: old thresholds vs new thresholds."""
    d = json.loads((ROOT / "reports/platform/pcba/alignment_halfB.json").read_text(encoding="utf-8"))
    out = {}
    for variant in ("station", "recadrée"):
        for prod in [None] + PRODUCTS:
            sel = [r for r in d["rows"] if r["variant"] == variant and (prod is None or r["product"] == prod)]
            res = {}
            for name, use_al in (("seuils_actuels", False), ("seuils_redressés", True)):
                ok = lambda r: r["with_alignment"]["status"] == "ok" and r["with_alignment"]["product"] == r["product"]
                def flag(r):
                    w = r["with_alignment"]
                    t = thr_al[r["product"]] if (use_al and w["aligned"]) else thr[r["product"]]
                    return w["score"] >= t
                an = [r for r in sel if r["label"] == "anomaly"]
                no = [r for r in sel if r["label"] == "normal"]
                judged = [r for r in sel if ok(r)]
                # ranking score in threshold units, so that straightened and plain photos are comparable
                units = [r["with_alignment"]["score"] / (thr_al[r["product"]] if (use_al and r["with_alignment"]["aligned"]) else thr[r["product"]])
                         for r in judged]
                res[name] = {"judged": len(judged),
                             "recall": round(sum(ok(r) and flag(r) for r in an) / max(len(an), 1), 4),
                             "false_alarm_rate": round(sum(ok(r) and flag(r) for r in no) / max(len(no), 1), 4),
                             "I_AUROC_judged_threshold_units": (lambda v: None if v is None else round(v, 4))(
                                 plat26.auroc(units, [int(r["label"] == "anomaly") for r in judged]))}
            out[f"{variant}/{prod or 'tous'}"] = res
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default=str(Path.home() / "Downloads/visa_moitie_A.zip"))
    ap.add_argument("--limit", type=int, default=0, help="debug: images per product and label")
    ap.add_argument("--write", action="store_true", help="store threshold_aligned in models/pcba/<product>/model.json")
    a = ap.parse_args()
    extract(a.zip)
    rows = score_half_a(a.limit)
    metas = {p: json.loads((ROOT / f"models/pcba/{p}/model.json").read_text(encoding="utf-8")) for p in PRODUCTS}
    thr = {p: float(metas[p]["threshold"]) for p in PRODUCTS}
    thr_al, per = {}, {}
    for p in PRODUCTS:
        s = [r["score"] for r in rows if r["product"] == p and r["label"] == "normal" and r["aligned"]
             and r["status"] == "ok" and r["matched"] == p]
        s_an = [r["score"] for r in rows if r["product"] == p and r["label"] == "anomaly" and r["aligned"]
                and r["status"] == "ok" and r["matched"] == p]
        thr_al[p] = threshold_for_fpr(np.asarray(s), FPR) if len(s) >= 20 else thr[p]
        per[p] = {"threshold": round(thr[p], 4), "threshold_aligned": round(thr_al[p], 4), "n_normal_aligned_A": len(s),
                  "n_anomaly_aligned_A": len(s_an),
                  "recall_A_aligned_at_new": round(float(np.mean(np.asarray(s_an) >= thr_al[p])), 4) if s_an else None,
                  "normal_median_aligned_A": round(float(np.median(s)), 4) if s else None,
                  "normal_median_A_unaligned_model_json": round(float(metas[p].get("normal_score_median_A", float("nan"))), 4)}
    res = {"note": "Seuils pour les photos REDRESSÉES, choisis sur la moitié A de VisA (5 % des normales redressées de A "
                   "au-dessus), vérifiés sur la moitié B à partir des scores enregistrés (alignment_halfB.json).",
           "rule": f"quantile {1 - FPR:.2f} des scores des photos normales de A redressées par la politique déployée "
                   "(photos de station + recadrage aléatoire graine 1611)",
           "per_product": per, "half_B": rescore_half_b(thr, thr_al), "n_images_A": len(rows) // 2, "rows_A": rows}
    out = ROOT / "reports/platform/pcba/aligned_thresholds.json"
    if not a.limit:
        out.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("per_product", "half_B", "n_images_A")}, indent=1, ensure_ascii=False))
    if a.write and not a.limit:
        for p in PRODUCTS:
            m = metas[p]
            m["threshold_aligned"] = per[p]["threshold_aligned"]
            m["threshold_aligned_rule"] = ("5 % of half-A normal images STRAIGHTENED by the deployed policy above "
                                           f"(n = {per[p]['n_normal_aligned_A']}, scripts/plat_27_pcba_aligned_thresholds.py)")
            (ROOT / f"models/pcba/{p}/model.json").write_text(json.dumps(m, indent=1, ensure_ascii=False), encoding="utf-8")
        print("model.json mis à jour (threshold_aligned)")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
