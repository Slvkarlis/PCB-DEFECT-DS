"""Install the PCBA anomaly models produced by colab/NB11 and check them on this CPU.

Input : pcba_result.zip (downloaded by the notebook; default: ~/Downloads/pcba_result.zip)
Output: models/pcba/{pcba_backbone.onnx, pcb1..pcb4/{bank.npy, model.json, reference.jpg}}
        reports/platform/pcba/{summary.json, onnx_check.json, cpu_parity.json, demo_*.jpg}
Parity: the 4 test images per product saved by the notebook (256x256 model inputs) are scored again here with
ONNX Runtime + numpy; the scores must equal the PyTorch/GPU scores (relative difference < 1 %).

Run: ./.venv/Scripts/python.exe -I scripts/plat_23_install_pcba.py [--zip path]
"""
from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np

from pcbdet.common.paths import ROOT
from pcbdet.service.pcba import PcbaAnomalyAnalyzer, nn_dist


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default=str(Path.home() / "Downloads/pcba_result.zip"))
    a = ap.parse_args()
    tmp = Path(tempfile.mkdtemp())
    with zipfile.ZipFile(a.zip) as z:
        z.extractall(tmp)
    ex = tmp / "export"
    dst = ROOT / "models/pcba"
    rep = ROOT / "reports/platform/pcba"
    dst.mkdir(parents=True, exist_ok=True)
    rep.mkdir(parents=True, exist_ok=True)
    shutil.copy(ex / "pcba_backbone.onnx", dst / "pcba_backbone.onnx")
    cats = sorted(d.name for d in ex.iterdir() if d.is_dir() and (d / "bank.npy").exists())
    for c in cats:
        (dst / c).mkdir(exist_ok=True)
        for f in ("bank.npy", "model.json", "reference.jpg"):
            shutil.copy(ex / c / f, dst / c / f)
    shutil.copy(tmp / "summary.json", rep / "summary.json")
    shutil.copy(ex / "onnx_check.json", rep / "onnx_check.json")
    print("installed:", cats)

    an = PcbaAnomalyAnalyzer(dst)
    rows = []
    for c in cats:
        for p in json.loads((ex / "parity" / f"{c}.json").read_text(encoding="utf-8")):
            img = cv2.imread(str(ex / "parity" / p["file"]))          # already the 256x256 model input
            t0 = time.perf_counter()
            q, (h, w) = an.features(img)
            d = nn_dist(q, *an._bank(c))
            s = float(d.max())
            rows.append({"product": c, "file": p["file"], "label": p["label"], "torch_gpu": round(p["torch_score"], 5),
                         "onnx_cpu": round(s, 5), "rel_diff": round(abs(s - p["torch_score"]) / p["torch_score"], 5),
                         "seconds": round(time.perf_counter() - t0, 3)})
    worst = max(r["rel_diff"] for r in rows)
    # full pipeline on one demo photo per product (product recognition + map), and the timing on this PC
    demos = []
    for c in cats:
        f = ex / "parity" / f"{c}_demo_anomalie.jpg"
        if not f.exists():
            continue
        img = cv2.imread(str(f))
        t0 = time.perf_counter()
        r = an(img)
        demos.append({"photo": f.name, "true_product": c, "recognised": r.get("product") or r["match"].get("product"),
                      "status": r["status"], "score": r.get("score"), "threshold": r.get("threshold"),
                      "anomalous": r.get("anomalous"), "regions": len(r.get("regions", [])), "seconds": round(time.perf_counter() - t0, 2)})
        from pcbdet.service.render import annotate
        vis = annotate(img, {"modules": {"pcba_anomaly": r}}, max_side=1200)
        cv2.imwrite(str(rep / f"demo_{c}.jpg"), vis, [cv2.IMWRITE_JPEG_QUALITY, 88])
        shutil.copy(f, rep / f"photo_{c}_anomalie.jpg")
    out = {"parity": rows, "max_rel_diff": worst, "parity_ok": worst < 0.01, "demo_full_photos": demos}
    (rep / "cpu_parity.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({"max_rel_diff": worst, "demos": demos}, indent=1))


if __name__ == "__main__":
    main()
