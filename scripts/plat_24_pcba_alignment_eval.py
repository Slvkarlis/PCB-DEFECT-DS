"""Does straightening a photo on its identified library reference let PatchCore judge rotated / zoomed photos?

Library = the 4 VisA reference photos (models/pcba/pcbX/reference.jpg, NORMAL training photos).
Tests, for each product, under several rotations / scales / brightness:
  * the anomalous photo reports/platform/pcba/photo_pcbX_anomalie.jpg (a DIFFERENT photo from the reference,
    half B of VisA, never used to build the bank);
  * the reference photo itself (normal; it is a training photo, so this only checks that straightening does not
    CREATE false alarms, it is not a false-alarm rate).
Each case is analysed without and with alignment. Transformed photos keep the whole board in view (canvas enlarged,
border = mirrored background, closer to a real photo than a flat colour).

Run: ./.venv/Scripts/python.exe -I scripts/plat_24_pcba_alignment_eval.py   (≈ 6 min on the 2-core CPU)
Output: reports/platform/pcba/alignment_eval.json
Policy evaluated: the deployed one (pcba.needs_alignment: straighten only if rotation > 3° or scale off by > 10 %,
or if no product recognises the photo as framed).
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

from pcbdet.common.paths import ROOT
from pcbdet.service.identify import BoardLibrary
from pcbdet.service.pcba import PcbaAnomalyAnalyzer

PRODUCTS = ["pcb1", "pcb2", "pcb3", "pcb4"]
CASES = [(0, 1.0, 1.0), (5, 1.0, 1.0), (12, 0.8, 0.8), (25, 0.9, 1.0), (45, 0.8, 1.0), (90, 1.0, 1.0),
         (180, 1.0, 1.0), (0, 0.7, 1.0), (8, 1.15, 1.2)]   # (rotation degrees, scale, brightness factor)


def transform(img: np.ndarray, deg: float, scale: float, bright: float) -> np.ndarray:
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), deg, scale)
    c, s = abs(M[0, 0]), abs(M[0, 1])
    W, H = int(np.ceil(h * s + w * c)), int(np.ceil(h * c + w * s))   # enlarged canvas: the whole board stays in view
    W, H = max(W, w), max(H, h)
    M[0, 2] += W / 2 - w / 2
    M[1, 2] += H / 2 - h / 2
    out = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    return cv2.convertScaleAbs(out, alpha=bright)


def summary(r: dict) -> dict:
    return {"status": r["status"], "product": r.get("product"), "score": r.get("score"), "threshold": r.get("threshold"),
            "anomalous": r.get("anomalous"), "zones": len(r.get("regions") or [])}


def main() -> None:
    an = PcbaAnomalyAnalyzer()
    if not an.available:
        sys.exit("PCBA models absent (scripts/plat_23_install_pcba.py)")
    tmp = Path(tempfile.mkdtemp(prefix="pcba_align_"))
    lib = BoardLibrary(tmp / "boards")
    refs = {}
    for p in PRODUCTS:
        ref = cv2.imread(str(ROOT / f"models/pcba/{p}/reference.jpg"))
        refs[p] = ref
        lib.add(ref, f"VisA {p}", board_type="assembled")
    rows = []
    t0 = time.perf_counter()
    for p in PRODUCTS:
        sources = {"anomalie": cv2.imread(str(ROOT / f"reports/platform/pcba/photo_{p}_anomalie.jpg")), "normale (référence)": refs[p]}
        for kind, src in sources.items():
            for deg, sc, br in CASES:
                im = transform(src, deg, sc, br)
                idf = lib.identify(im)
                b = idf.get("identified")
                align = None
                if b and b.get("affine_to_reference") is not None:
                    align = {"affine": b["affine_to_reference"], "size": lib.get(b["id"])["size"], "board": b["name"]}
                before = summary(an(im))
                after = an(im, align=align)
                row = {"product": p, "photo": kind, "rotation": deg, "scale": sc, "brightness": br,
                       "identified": b["name"] if b else None, "inliers": b["inliers"] if b else None,
                       "without_alignment": before, "with_alignment": summary(after),
                       "alignment_applied": bool((after.get("alignment") or {}).get("applied"))}
                rows.append(row)
                print(f"{p} {kind:20s} rot {deg:4} sc {sc} br {br} | id {row['identified']} | "
                      f"sans: {before['status']} {before['product']} {before['score']} | "
                      f"avec: {row['with_alignment']['status']} {row['with_alignment']['product']} {row['with_alignment']['score']} "
                      f"anom={row['with_alignment']['anomalous']}", flush=True)

    def rate(sel, mode, pred):
        s = [r for r in rows if sel(r)]
        return {"n": len(s), "ok": sum(pred(r[mode]) for r in s)}
    an_ = lambda r: r["photo"] == "anomalie"
    no_ = lambda r: r["photo"] != "anomalie"
    judged = lambda x: x["status"] == "ok"
    res = {"note": "4 produits VisA ; anomalies = 1 photo par produit (moitié B) ; normales = photo de référence "
                   "(image d'entraînement : vérifie seulement que le redressement ne crée pas de fausse alarme).",
           "cases": [{"rotation": d, "scale": s, "brightness": b} for d, s, b in CASES],
           "anomalies_detected": {m: rate(an_, m, lambda x: judged(x) and x["anomalous"]) for m in ("without_alignment", "with_alignment")},
           "anomalies_judged": {m: rate(an_, m, judged) for m in ("without_alignment", "with_alignment")},
           "normal_conforme": {m: rate(no_, m, lambda x: judged(x) and not x["anomalous"]) for m in ("without_alignment", "with_alignment")},
           "normal_judged": {m: rate(no_, m, judged) for m in ("without_alignment", "with_alignment")},
           "identified": sum(bool(r["identified"]) for r in rows), "n": len(rows),
           "wrong_product_with_alignment": sum(1 for r in rows if r["with_alignment"]["product"] not in (None, r["product"])),
           "time_s": round(time.perf_counter() - t0, 1), "rows": rows}
    out = ROOT / "reports/platform/pcba/alignment_eval.json"
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k not in ("rows", "cases")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
