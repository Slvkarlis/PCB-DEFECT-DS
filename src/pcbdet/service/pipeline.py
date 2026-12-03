"""Orchestration of one inspection: routing by board type, modules, overall verdict.

    photo ──► identification (library of known boards, optional)
          ──► board type: "bare" | "assembled" | "auto"
                bare      → bare-PCB defect detector (E013, unchanged)
                assembled → component detector (+ BOM check) + PCBA anomaly model of the matching product
                auto      → component detector decides (>= AUTO_MIN_COMPONENTS confident parts → assembled)
          ──► overall verdict = worst of (defect verdict, PCBA anomaly verdict, BOM verdict)

Routing matters: the defect detector only learned BARE copper boards; on an assembled board its output
is meaningless (docs/PLATEFORME.md, D-P04).
"""
from __future__ import annotations

import time

import cv2
import numpy as np

from pcbdet.service import bom as bom_mod
from pcbdet.service.assistant import Assistant
from pcbdet.service.components import ComponentAnalyzer
from pcbdet.service.defects import BareDefectAnalyzer
from pcbdet.service.identify import BoardLibrary
from pcbdet.service.ocr import MarkingReader
from pcbdet.service.pcba import PcbaAnomalyAnalyzer
from pcbdet.service.storage import Store

AUTO_MIN_COMPONENTS = 3
AUTO_MIN_SCORE = 0.5
ORDER = ["CONFORME", "À VÉRIFIER", "NON CONFORME"]


def decode(data: bytes) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("image illisible (formats acceptés : JPG, PNG, BMP, TIFF, WEBP)")
    return img


class Platform:
    def __init__(self, store: Store | None = None, library: BoardLibrary | None = None):
        self.defects = BareDefectAnalyzer()
        self.components = ComponentAnalyzer()
        self.pcba = PcbaAnomalyAnalyzer()
        self.ocr = MarkingReader()
        self.library = library or BoardLibrary()
        self.store = store or Store()
        self.assistant = Assistant()

    def info(self) -> dict:
        return {
            "modules": {
                "defects": self.defects.info(),
                "components": self.components.info(),
                "bom": {"available": True, "needs": "détecteur de composants" if not self.components.available else None},
                "identification": {"available": True, "boards": len(self.library.boards())},
                "pcba_anomaly": self.pcba.info(),
                "markings": self.ocr.info(),
                "assistant": self.assistant.info(),
                "design_compare": {"available": True, "experimental": True,
                                   "reason": "expérimental : Gerber cuivre vs photo de carte nue, validé seulement sur cartes synthétiques"},
            }
        }

    # ------------------------------------------------------------------------------------------
    def analyze(self, data: bytes, filename: str = "", board_type: str = "auto", scale: str = "auto",
                bom_csv: str | None = None, identify: bool = True, sensitivity: str = "standard",
                gerber: str | None = None) -> dict:
        t0 = time.perf_counter()
        img = decode(data)
        iid = self.store.new_id()
        ext = "." + (filename.rsplit(".", 1)[-1].lower() if "." in filename else "jpg")
        if ext not in (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"):
            ext = ".jpg"
        self.store.save_image(iid, data, ext)
        mods: dict = {}
        notes: list[str] = []

        if identify:
            mods["identification"] = self.library.identify(img)
        board = (mods.get("identification") or {}).get("identified")
        if board and not bom_csv:
            bom_csv = self.library.bom(board["id"])
            if bom_csv:
                notes.append(f"BOM de la carte identifiée « {board['name']} » utilisée.")
        if board and board_type == "auto":
            bt = (self.library.get(board["id"]) or {}).get("board_type")
            if bt in ("bare", "assembled"):
                board_type = bt
                notes.append(f"type de carte pris dans la bibliothèque : {bt}")

        routed = board_type
        if board_type in ("assembled", "auto") and self.components.available:
            mods["components"] = self.components(img)
            if board_type == "auto":
                n = sum(1 for it in mods["components"]["items"] if it["score"] >= AUTO_MIN_SCORE)
                routed = "assembled" if n >= AUTO_MIN_COMPONENTS else "bare"
                notes.append(f"routage auto : {n} composant(s) confiant(s) → carte {'assemblée' if routed == 'assembled' else 'nue'}")
        elif board_type == "auto":
            routed = "bare"
            notes.append("routage auto : détecteur de composants non installé → carte supposée nue")
        elif board_type == "assembled":
            mods["components"] = self.components(img)  # returns "indisponible"

        if routed == "bare":
            mods["defects"] = self.defects(img, scale=scale, sensitivity=sensitivity)
        else:
            mods["defects"] = {"status": "non applicable",
                               "reason": "carte assemblée : le détecteur de défauts a appris sur des cartes nues "
                                         "(les anomalies des cartes assemblées sont traitées par le module PCBA)"}
            if self.pcba.available:
                align = None
                if board and board.get("affine_to_reference") is not None:
                    ref = self.library.get(board["id"]) or {}
                    if ref.get("size"):
                        align = {"affine": board["affine_to_reference"], "size": ref["size"], "board": board["name"]}
                mods["pcba_anomaly"] = self.pcba(img, align=align)
                if (mods["pcba_anomaly"].get("alignment") or {}).get("applied"):
                    notes.append(f"anomalies : photo redressée sur la référence « {board['name']} » "
                                 f"(rotation {mods['pcba_anomaly']['alignment']['rotation_deg']}°, "
                                 f"échelle {mods['pcba_anomaly']['alignment']['scale']})")
            if self.ocr.available and (mods.get("components") or {}).get("status") == "ok":
                mods["markings"] = self.ocr(img, mods["components"], max_ics=8)

        if gerber:
            if routed == "bare":
                from pcbdet.service.gerber import compare
                try:
                    dc = compare(img, gerber)
                    dc.pop("_debug", None)
                except ValueError as e:
                    dc = {"status": "erreur", "error": str(e)}
            else:
                dc = {"status": "non applicable", "reason": "la comparaison au Gerber cuivre ne concerne que les cartes nues"}
            mods["design_compare"] = dc

        if bom_csv:
            mods["bom"] = self._bom(bom_csv, mods.get("components"))

        result = {"id": iid, "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "filename": filename,
                  "image_size": [int(img.shape[1]), int(img.shape[0])], "board_type": routed,
                  "board_type_requested": board_type, "modules": mods, "notes": notes}
        result["verdict"] = self._verdict(mods)
        result["timing_s"] = {"total": round(time.perf_counter() - t0, 3)}
        self.store.put(result)
        return result

    def _bom(self, bom_csv: str, comp: dict | None) -> dict:
        try:
            parsed = bom_mod.parse_bom(bom_csv)
        except ValueError as e:
            return {"status": "erreur", "error": str(e)}
        if not comp or comp.get("status") != "ok":
            return {"status": "non vérifiable", "overall": "NON VÉRIFIABLE", "expected": parsed["expected"],
                    "reason": "aucun comptage de composants (carte nue ou détecteur absent)", "rows": [],
                    "unrecognised_lines": parsed["unrecognised"]}
        # the BOM uses the detector's own counting threshold (chosen on VALIDATION to minimise the counting
        # error, component_detector.json "conf"); a stricter 0.5 cut under-counted small parts badly
        conf = self.components.conf
        counts = dict(comp["counts"])
        res = bom_mod.verify(parsed, counts, supported=set(self.components.names))
        res.update(status="ok", expected=parsed["expected"], count_threshold=conf)
        if getattr(self.components, "conf_per_class", None):   # step D: per-type thresholds (types not listed keep count_threshold)
            res["count_threshold_per_type"] = dict(self.components.conf_per_class)
        err = self.components.meta.get("metrics", {}).get("test_counting", {}).get("total_rel_error")
        if err is not None:  # the measured reliability of the counts, shown next to every BOM result
            res["caveat"] = (res.get("caveat", "") + f" Fiabilité mesurée du comptage : erreur relative ≈ {err:.0%} "
                             "par type sur le jeu de test RF100 (annotations incomplètes, donc pessimiste) — "
                             "comptage indicatif, à confirmer visuellement.").strip()
        return res

    @staticmethod
    def _verdict(mods: dict) -> dict:
        parts = []
        d = mods.get("defects", {})
        if d.get("status") == "ok":
            parts.append(d["verdict"])
        g = mods.get("design_compare", {})
        if g.get("status") == "ok" and g.get("n_findings"):
            parts.append({"verdict": "À VÉRIFIER", "reason": f"{g['n_findings']} écart(s) avec le Gerber (expérimental)",
                          "counts": {}, "caveat": "comparaison au plan expérimentale : à confirmer visuellement"})
        a = mods.get("pcba_anomaly", {})
        if a.get("status") == "ok" and a.get("verdict"):
            parts.append(a["verdict"])
        b = mods.get("bom", {})
        if b.get("overall") == "ÉCARTS":
            parts.append({"verdict": "À VÉRIFIER", "reason": "écarts entre la BOM et les composants comptés",
                          "counts": {}, "caveat": b.get("caveat", "")})
        if not parts:
            return {"verdict": "NON ÉVALUÉ", "reason": "aucun module de contrôle applicable à cette image", "counts": {}, "caveat": ""}
        worst = max(parts, key=lambda p: ORDER.index(p["verdict"]))
        reasons = "; ".join(p["reason"] for p in parts)
        return {**worst, "reason": reasons}

    # ------------------------------------------------------------------------------------------
    def attach_bom(self, iid: str, bom_csv: str) -> dict:
        r = self.store.get(iid)
        if r is None:
            raise KeyError(iid)
        r["modules"]["bom"] = self._bom(bom_csv, r["modules"].get("components"))
        r["verdict"] = self._verdict(r["modules"])
        self.store.put(r)
        return r

    def ask(self, iid: str, question: str) -> dict:
        r = self.store.get(iid)
        if r is None:
            raise KeyError(iid)
        img = None
        if self.assistant.remote is not None:          # the photo is sent only when Claude is enabled
            p = self.store.image_path(iid)
            if p is not None:
                im = cv2.imread(str(p))
                if im is not None:
                    s = 1568 / max(im.shape[:2])
                    if s < 1:
                        im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
                    img = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
        return self.assistant.ask(question, r, img)
