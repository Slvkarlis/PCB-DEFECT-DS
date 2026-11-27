"""Bare-PCB defect analysis: a thin wrapper around the EXISTING pipeline (unchanged model E013).

    image -> scale factor (given | auto trace width | multi) -> TiledPredictor(OnnxBackend) ->
    per-class thresholds (models/final/pcb_detector_thresholds.json) -> findings + severity + verdict

The numbers in reports/rapport_partie1.md stay valid because the model, the tiling, the merge rule and
the thresholds are the same objects as in scripts/demo.py.
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import numpy as np

from pcbdet.common.paths import ROOT
from pcbdet.service.severity import CONFIRM_BELOW, LABELS_FR, severity_of, verdict

MODEL = ROOT / "models/final/pcb_detector.onnx"
MULTI = [0.25, 0.35, 0.5, 0.7, 1.0, 1.4]


class BareDefectAnalyzer:
    name = "defects"

    def __init__(self, model: str | Path = MODEL, threads: int | None = None):
        self.model_path = Path(model)
        self.available = self.model_path.exists()
        self._pred = None
        self._lock = threading.Lock()
        self.threads = threads
        if self.available:
            meta = json.loads(self.model_path.with_suffix(".json").read_text(encoding="utf-8"))
            self.names = meta["names"]
            self.meta = meta
            th = Path(str(self.model_path.with_suffix("")) + "_thresholds.json")
            self.thresholds = json.loads(th.read_text(encoding="utf-8")) if th.exists() else {}

    def info(self) -> dict:
        if not self.available:
            return {"available": False, "reason": f"modèle absent : {self.model_path.name}"}
        return {"available": True, "model": self.meta.get("source_experiment"), "classes": self.names,
                "labels_fr": LABELS_FR, "thresholds": {k: v["threshold"] for k, v in self.thresholds.items()},
                "board_type": "nu (cuivre, sans composants)"}

    def _predictor(self):
        if self._pred is None:
            from pcbdet.infer.backends import OnnxBackend
            from pcbdet.infer.tiled import TiledPredictor
            self._pred = TiledPredictor(OnnxBackend(self.model_path, intra_threads=self.threads), conf=0.01)
        return self._pred

    def scale_factor(self, img: np.ndarray, scale: str | float = "auto") -> tuple[float | list[float], str]:
        if scale == "auto":
            from pcbdet.infer.autoscale import estimate_trace_width
            est = estimate_trace_width(img)
            if est.factor:
                return float(np.clip(est.factor, 0.1, 4.0)), f"auto (largeur de piste ≈ {est.trace_px:.1f} px)"
            return 1.0, "auto impossible (pistes non détectées) → ×1"
        if scale == "multi":
            return MULTI, "multi-échelle"
        return float(np.clip(float(scale), 0.05, 4.0)), "facteur donné"

    def __call__(self, img: np.ndarray, scale: str | float = "auto", conf: float | None = None, sensitivity: str = "standard") -> dict:
        """sensitivity "standard": per-class thresholds chosen for ~90 % recall on validation (precision 79–97 %).
        "high" (mode haut rappel): every detection the model outputs (score >= 0.01) is kept; the extra ones
        (below the standard threshold) are marked "haut_rappel" and can only make the verdict "À VÉRIFIER".
        Measured on validation: recall goes up to the class "max_recall" (0.84–1.0); the precision of the extra
        detections was NOT measured (no validation predictions cached) -> expect many more false alarms."""
        if not self.available:
            return {"status": "indisponible", **self.info()}
        from pcbdet.infer.thresholds import apply_thresholds
        t0 = time.perf_counter()
        factor, how = self.scale_factor(img, scale)
        t1 = time.perf_counter()
        with self._lock:  # one ONNX session, requests served one at a time on a small CPU
            pred = self._predictor()
            det = pred(img, factor)
            n_tiles = pred.last_n_tiles
        t2 = time.perf_counter()
        std = apply_thresholds(det.scores, det.classes, self.names, self.thresholds)
        if conf is not None:
            keep = det.scores >= conf
        elif sensitivity == "high":
            keep = det.scores >= 0.01
        else:
            keep = std
        extra = (keep & ~std)[keep]
        det = det.filter(keep)
        findings = []
        for k, (b, s, c) in enumerate(zip(det.boxes, det.scores, det.classes)):
            cls = self.names[int(c)]
            x1, y1, x2, y2 = (float(v) for v in b)
            findings.append({
                "id": k + 1, "class": cls, "label": LABELS_FR.get(cls, cls), "score": round(float(s), 4),
                "box": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                "center": [round((x1 + x2) / 2, 1), round((y1 + y2) / 2, 1)],
                "size_px": [round(x2 - x1, 1), round(y2 - y1, 1)],
                "severity": severity_of(cls), "to_confirm": bool(s < CONFIRM_BELOW or extra[k]),
                "haut_rappel": bool(extra[k]),
            })
        std_f = [f for f in findings if not f["haut_rappel"]]
        v = verdict(std_f)
        n_extra = len(findings) - len(std_f)
        if n_extra:
            v["reason"] += f" ; mode haut rappel : {n_extra} détection(s) supplémentaire(s) de faible confiance à contrôler"
            if v["verdict"] == "CONFORME":
                v["verdict"] = "À VÉRIFIER"
            v["caveat"] = ("Mode haut rappel : les détections sous le seuil standard sont affichées (marquées « haut rappel ») ; "
                           "rappel maximal mesuré en validation " + ", ".join(f"{LABELS_FR.get(k, k)} {t['max_recall']:.0%}" for k, t in self.thresholds.items())
                           + " ; leur précision n'a pas été mesurée : beaucoup sont de fausses alarmes.")
        return {
            "status": "ok", "model": self.meta.get("source_experiment"),
            "scale": factor if isinstance(factor, list) else round(factor, 4), "scale_mode": how,
            "tiles": n_tiles, "findings": findings, "verdict": v, "sensitivity": sensitivity,
            "timing_s": {"scale": round(t1 - t0, 3), "detect": round(t2 - t1, 3), "total": round(t2 - t0, 3)},
        }
