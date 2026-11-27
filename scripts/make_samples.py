"""Build samples/ : one test file per platform module, run each through the REAL pipeline (temporary store and
library, nothing written to var/), and write samples/resultats_attendus.json with what the platform answered.

Sources (all public): DeepPCB (MIT), VisA (CC BY 4.0), RF100 printed-circuit-board (CC BY 4.0), synthetic Gerber.
Run: ./.venv/Scripts/python.exe -I scripts/make_samples.py [--deeppcb-dir DIR]
"""
from __future__ import annotations

import argparse
import collections
import json
import shutil
import sys
import tempfile
from pathlib import Path

import cv2

from pcbdet.common.paths import ROOT
from pcbdet.service.identify import BoardLibrary
from pcbdet.service.pipeline import Platform
from pcbdet.service.storage import Store

OUT = ROOT / "samples"
RF = ROOT / "data/processed/components_rf100"
RF_NAMES = "Button Capacitor CapJ Clock Connector Diode EM Electro Ferrite IC Inductor Jumper Led Pads Pins Resistor ResJ ResNet Switch TP Transistor".split()
DEEPPCB_TYPES = {1: "open (coupure)", 2: "short (court-circuit)", 3: "mousebite (morsure)", 4: "spur (éperon)",
                 5: "spurious copper (cuivre en trop)", 6: "pin-hole (trou d'épingle)"}


def summarize(r: dict) -> dict:
    m = r["modules"]
    s = {"type_de_carte": r["board_type"], "verdict": r["verdict"]["verdict"], "raison": r["verdict"].get("reason"),
         "temps_s": r["timing_s"]["total"]}
    d = m.get("defects") or {}
    if d.get("status") == "ok":
        s["defauts"] = collections.Counter(f["class"] for f in d["findings"])
        s["defauts_haut_rappel_en_plus"] = sum(bool(f.get("haut_rappel")) for f in d["findings"])
    c = m.get("components") or {}
    if c.get("status") == "ok":
        s["composants"] = c.get("counts") or dict(collections.Counter(i["class"] for i in c["items"]))
    a = m.get("pcba_anomaly") or {}
    if a:
        s["anomalies"] = {k: a.get(k) for k in ("status", "product", "score", "threshold", "anomalous")} | {"zones": len(a.get("regions") or [])}
    g = m.get("design_compare") or {}
    if g.get("status") in ("ok", "alignement douteux"):
        s["gerber"] = {"status": g["status"], "ecc": g["alignment"]["ecc"], "ecarts": collections.Counter(f["kind"] for f in g["findings"])}
    k = m.get("markings") or {}
    if k.get("status") == "ok":
        s["marquages"] = [it.get("text") or it.get("reason") for it in k["items"]]
    b = m.get("bom") or {}
    if b:
        s["bom"] = {"verdict": b.get("overall"), "lignes": [{x: ln.get(x) for x in ("class", "expected", "detected", "status")} for ln in b.get("rows", [])]}
    i = m.get("identification") or {}
    if i.get("identified") or i.get("candidates") is not None:
        s["identification"] = (i.get("identified") or {}).get("name") or "inconnue"
    return s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--deeppcb-dir", default=None, help="folder with 00041000_test.jpg and 00041000.txt (DeepPCB, MIT)")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    cases = []

    # 1. bare board, real defects with ground truth (DeepPCB group 00041, MIT licence)
    if a.deeppcb_dir and (Path(a.deeppcb_dir) / "00041000_test.jpg").exists():
        shutil.copy(Path(a.deeppcb_dir) / "00041000_test.jpg", OUT / "01_carte_nue_deeppcb.jpg")
        gt = [l.split() for l in (Path(a.deeppcb_dir) / "00041000.txt").read_text().splitlines() if l.strip()]
        (OUT / "01_carte_nue_deeppcb_verite.txt").write_text(
            "# DeepPCB 00041000 : défauts annotés (x1 y1 x2 y2 type)\n" +
            "\n".join(f"{' '.join(g[:4])}  {DEEPPCB_TYPES[int(g[4])]}" for g in gt) + "\n", encoding="utf-8")
    if (OUT / "01_carte_nue_deeppcb.jpg").exists():
        cases += [("01_carte_nue_deeppcb.jpg", dict(board_type="bare", scale="1.0")),
                  ("01_carte_nue_deeppcb.jpg", dict(board_type="bare", scale="1.0", sensitivity="high"))]

    # 2. bare board + its Gerber (synthetic, experimental module)
    shutil.copy(ROOT / "reports/platform/gerber/synthetic_board_0_photo.jpg", OUT / "02_carte_nue_gerber_photo.jpg")
    shutil.copy(ROOT / "reports/platform/gerber/synthetic_board_0.gbr", OUT / "02_carte_nue_gerber.gbr")
    cases.append(("02_carte_nue_gerber_photo.jpg", dict(board_type="bare", gerber="02_carte_nue_gerber.gbr")))

    # 3-5. assembled boards, VisA (CC BY 4.0): real anomalies, and a normal board
    shutil.copy(ROOT / "reports/platform/pcba/photo_pcb3_anomalie.jpg", OUT / "03_pcba_pcb3_broches_tordues.jpg")
    shutil.copy(ROOT / "reports/platform/pcba/photo_pcb4_anomalie.jpg", OUT / "04_pcba_pcb4_anomalie.jpg")
    shutil.copy(ROOT / "models/pcba/pcb2/reference.jpg", OUT / "05_pcba_pcb2_normale.jpg")
    cases += [("03_pcba_pcb3_broches_tordues.jpg", dict(board_type="assembled")),
              ("04_pcba_pcb4_anomalie.jpg", dict(board_type="assembled")),
              ("05_pcba_pcb2_normale.jpg", dict(board_type="assembled"))]

    # 6. components + BOM (RF100 test image, CC BY 4.0); BOM written from the dataset annotation
    shutil.copy(RF / "images/test/test_00038.jpg", OUT / "06_composants_rf100.jpg")
    cnt = collections.Counter(RF_NAMES[int(l.split()[0])] for l in (RF / "labels/test/test_00038.txt").read_text().splitlines() if l.strip())
    bom = ("Designator,Quantity,Type\n"
           f"R1-R{cnt['Resistor']},{cnt['Resistor']},resistor\n"
           f"C1-C{cnt['Capacitor']},{cnt['Capacitor']},capacitor\n"
           f"U1-U{cnt['IC']},{cnt['IC']},ic\n"
           f"J1-J{cnt['Connector']},{cnt['Connector']},connector\n")
    (OUT / "06_bom_exacte.csv").write_text(bom, encoding="utf-8")
    (OUT / "06_bom_erronee.csv").write_text(bom.replace(f"U1-U{cnt['IC']},{cnt['IC']},ic", "U1-U20,20,ic")
                                            + "Q1-Q3,3,transistor\nR50,1,10k 1% 0603\n", encoding="utf-8")
    cases += [("06_composants_rf100.jpg", dict(board_type="auto", bom="06_bom_exacte.csv")),
              ("06_composants_rf100.jpg", dict(board_type="auto", bom="06_bom_erronee.csv"))]

    # 7. identification: the pcb3 board registered in a library, then a rotated / smaller / darker photo of it
    im = cv2.imread(str(OUT / "03_pcba_pcb3_broches_tordues.jpg"))
    h, w = im.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), 12, 0.8)
    cv2.imwrite(str(OUT / "07_identification_pcb3_tournee.jpg"), cv2.convertScaleAbs(cv2.warpAffine(im, M, (w, h), borderValue=(30, 30, 30)), alpha=0.8))
    cases.append(("07_identification_pcb3_tournee.jpg", dict(board_type="auto", library=True)))

    tmp = Path(tempfile.mkdtemp(prefix="pcb_samples_"))
    lib = BoardLibrary(tmp / "boards")
    plat = Platform(store=Store(tmp / "var"), library=lib)
    results = []
    for fname, kw in cases:
        kw = dict(kw)
        if kw.pop("library", False):
            lib.add(cv2.imread(str(OUT / "03_pcba_pcb3_broches_tordues.jpg")), "Capteur IR (VisA pcb3)", "A", board_type="assembled")
        if "bom" in kw:
            kw["bom_csv"] = (OUT / kw.pop("bom")).read_text(encoding="utf-8")
        if "gerber" in kw:
            kw["gerber"] = (OUT / kw["gerber"]).read_text(encoding="ascii")
        opts = {k: (v if k not in ("bom_csv", "gerber") else "(fichier)") for k, v in kw.items()}
        r = plat.analyze((OUT / fname).read_bytes(), filename=fname, **kw)
        s = summarize(r)
        results.append({"fichier": fname, "options": opts, "resultat": s})
        print(fname, opts, "->", s["verdict"], "|", s.get("raison"), flush=True)
    (OUT / "resultats_attendus.json").write_text(json.dumps(results, indent=1, ensure_ascii=False, default=dict), encoding="utf-8")
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
