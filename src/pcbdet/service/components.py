"""Electronic component detection on ASSEMBLED boards (resistors, capacitors, ICs, connectors...).

Model: a YOLO detector exported to ONNX (`models/components/component_detector.onnx` + `.json`),
trained separately on Colab (notebook `colab/NB10_composants.ipynb`) on the RF100
"printed-circuit-board" set (CC BY 4.0). It is a DIFFERENT model from the bare-PCB defect detector:
mixing both tasks in one network would compete with the defect classes (see docs/PLATEFORME.md, D-P03).

Until that file exists, the module reports itself unavailable; nothing is guessed.

Inference: the whole photo is resized to the training size. RF100 images are whole boards STRETCHED to
a 640x640 square, so by default the photo is stretched the same way ("resize": "stretch" in the json;
"letterbox" keeps the aspect ratio for a model trained that way).
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from pcbdet.common.paths import ROOT

MODEL = ROOT / "models/components/component_detector.onnx"

# canonical class -> (French label, designator prefixes, one-line role). Used for display, the BOM
# matching and the assistant. This is general electronics knowledge, not a model output.
CATALOG = {
    "resistor": ("résistance", ["R"], "Limite le courant ou fixe une tension (diviseur, polarisation, tirage)."),
    "resistor_network": ("réseau de résistances", ["RN", "RP"], "Plusieurs résistances dans un boîtier (tirages de bus)."),
    "capacitor": ("condensateur", ["C"], "Stocke une charge : découplage de l'alimentation, filtrage, temporisation."),
    "electrolytic_capacitor": ("condensateur électrolytique", ["C", "CE"], "Grande capacité polarisée : réservoir d'énergie, filtrage d'alimentation. Sens de montage important."),
    "inductor": ("inductance", ["L"], "Stocke l'énergie magnétique : filtrage, convertisseurs à découpage."),
    "ferrite_bead": ("ferrite", ["FB", "L"], "Filtre le bruit haute fréquence sur une ligne."),
    "diode": ("diode", ["D"], "Laisse passer le courant dans un seul sens : protection, redressement. Polarisée."),
    "led": ("LED", ["LED", "D"], "Diode électroluminescente : voyant d'état. Polarisée."),
    "transistor": ("transistor", ["Q", "T"], "Interrupteur ou amplificateur commandé (MOSFET, bipolaire)."),
    "ic": ("circuit intégré", ["U", "IC"], "Fonction complexe (microcontrôleur, régulateur, ampli op, mémoire...). Le marquage indique la référence."),
    "connector": ("connecteur", ["J", "P", "CN", "X"], "Liaison avec l'extérieur (alimentation, signaux, câbles)."),
    "clock": ("quartz / oscillateur", ["Y", "X", "XTAL"], "Fournit la fréquence d'horloge d'un circuit numérique."),
    "switch": ("interrupteur", ["SW", "S"], "Commande manuelle."),
    "button": ("bouton", ["SW", "BTN", "S"], "Poussoir : reset, boot, entrée utilisateur."),
    "jumper": ("cavalier / strap", ["JP", "J"], "Liaison configurable ou pont de 0 ohm."),
    "test_point": ("point de test", ["TP"], "Point de mesure pour le test en production."),
    "em": ("blindage / élément électromécanique", ["EM"], "Pièce électromécanique (blindage, buzzer...)."),
    "pads": ("pastilles", [], "Zone de cuivre de brasage, éventuellement sans composant."),
    "pins": ("broches", [], "Broches traversantes."),
}

# raw dataset label (lower case) -> canonical class
ALIASES = {
    # RF100 "Resistor/Capacitor Jumper" = the same small SMD parts labelled by other annotators
    # (reports/platform/components_ambiguous_classes.jpg, docs/PLATEFORME.md D-P09)
    "resistor": "resistor", "resistor network": "resistor_network", "resistor jumper": "resistor",
    "capacitor": "capacitor", "capacitor jumper": "capacitor", "electrolytic capacitor": "electrolytic_capacitor",
    "inductor": "inductor", "ferrite bead": "ferrite_bead", "diode": "diode", "led": "led",
    "transistor": "transistor", "ic": "ic", "connector": "connector", "clock": "clock", "switch": "switch",
    "button": "button", "jumper": "jumper", "test point": "test_point", "em": "em", "pads": "pads", "pins": "pins",
}


def canonical(raw: str) -> str | None:
    return ALIASES.get(raw.strip().lower())


def label_fr(cls: str) -> str:
    return CATALOG.get(cls, (cls,))[0]


def letterbox(img: np.ndarray, size: int) -> tuple[np.ndarray, float, tuple[int, int]]:
    h, w = img.shape[:2]
    r = size / max(h, w)
    nh, nw = max(1, round(h * r)), max(1, round(w * r))
    im = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if r < 1 else cv2.INTER_LINEAR)
    out = np.full((size, size, 3), 114, np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    out[top:top + nh, left:left + nw] = im
    return out, r, (left, top)


class ComponentAnalyzer:
    name = "components"

    def __init__(self, model: str | Path = MODEL, threads: int | None = None):
        self.model_path = Path(model)
        self.available = self.model_path.exists() and self.model_path.with_suffix(".json").exists()
        self._backend = None
        self._lock = threading.Lock()
        self.threads = threads
        if self.available:
            self.meta = json.loads(self.model_path.with_suffix(".json").read_text(encoding="utf-8"))
            self.raw_names = self.meta["names"]
            self.names = [canonical(n) or n.strip().lower().replace(" ", "_") for n in self.raw_names]
            self.imgsz = int(self.meta.get("imgsz", 640))
            self.conf = float(self.meta.get("conf", 0.35))
            # optional counting threshold per type, chosen on the clean validation set (docs/PLATEFORME.md § 9.7b, step D);
            # types not listed keep "conf"
            self.conf_per_class = {str(k): float(v) for k, v in self.meta.get("conf_per_class", {}).items()}
            self.resize = self.meta.get("resize", "stretch")
            self.max_det = int(self.meta.get("max_det", 1000))  # dense boards: ~200 parts per image
            # classes that are not components (whole board, "unknown") are never reported
            self.ignore = {i for i, n in enumerate(self.raw_names) if n.strip().lower() in
                           {"printed-circuit-board", "unknown unlabeled", "unknown"}}

    def info(self) -> dict:
        if not self.available:
            return {"available": False, "reason": "modèle de composants pas encore entraîné "
                    "(notebook colab/NB10_composants.ipynb, puis copier l'ONNX dans models/components/)"}
        return {"available": True, "model": self.meta.get("source"), "classes": sorted(set(self.names)),
                "metrics": self.meta.get("metrics", {}), "conf": self.conf}

    def _backend_(self):
        if self._backend is None:
            from pcbdet.infer.backends import OnnxBackend
            self._backend = OnnxBackend(self.model_path, intra_threads=self.threads, imgsz=self.imgsz, max_det=self.max_det)
        return self._backend

    def __call__(self, img: np.ndarray, conf: float | None = None) -> dict:
        if not self.available:
            return {"status": "indisponible", **self.info()}
        per_class = self.conf_per_class if conf is None else {}
        conf = self.conf if conf is None else conf
        run_conf = min([conf, *per_class.values()])
        t0 = time.perf_counter()
        if self.resize == "stretch":  # RF100 images were stretched to a square: do the same
            h, w = img.shape[:2]
            shrink = max(h, w) > self.imgsz  # same interpolation choice as Ultralytics (linear when enlarging)
            x = cv2.resize(img, (self.imgsz, self.imgsz), interpolation=cv2.INTER_AREA if shrink else cv2.INTER_LINEAR)
            rx, ry, left, top = self.imgsz / w, self.imgsz / h, 0, 0
        else:
            x, r, (left, top) = letterbox(img, self.imgsz)
            rx = ry = r
        with self._lock:
            b, s, c = self._backend_()([x], conf=run_conf)[0]
        items = []
        for bb, ss, cc in zip(b, s, c):
            if int(cc) in self.ignore:
                continue
            x1, y1, x2, y2 = ((bb[0] - left) / rx, (bb[1] - top) / ry, (bb[2] - left) / rx, (bb[3] - top) / ry)
            cls = self.names[int(cc)]
            if float(ss) < per_class.get(cls, conf):
                continue
            items.append({"class": cls, "label": label_fr(cls), "score": round(float(ss), 4),
                          "box": [round(float(v), 1) for v in (x1, y1, x2, y2)],
                          "center": [round(float((x1 + x2) / 2), 1), round(float((y1 + y2) / 2), 1)]})
        items.sort(key=lambda d: (d["center"][1], d["center"][0]))  # reading order
        for k, it in enumerate(items):
            it["id"] = k + 1
        counts: dict[str, int] = {}
        for it in items:
            counts[it["class"]] = counts.get(it["class"], 0) + 1
        return {"status": "ok", "model": self.meta.get("source"), "items": items, "counts": counts,
                "catalog": {k: {"label": v[0], "role": v[2]} for k, v in CATALOG.items() if k in counts},
                "timing_s": {"total": round(time.perf_counter() - t0, 3)}}
