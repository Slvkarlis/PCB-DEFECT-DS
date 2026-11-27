"""EXPERIMENTAL — reading the markings printed on integrated circuits (OCR), CPU only.

Models (OpenCV model zoo, Apache-2.0, run by OpenCV's own DNN module: no extra package):
  * text detection  : PP-OCRv3 DB detector (models/ocr/text_detection_en_ppocrv3_2023may.onnx)
  * text recognition: CRNN, English letters + digits, CTC decoding (models/ocr/text_recognition_CRNN_EN_2021sep.onnx)
Pipeline: the component detector gives the IC boxes -> each IC is cropped (with a margin), enlarged so that
text is readable, text lines are detected, each line is straightened and read.

Limits (docs/PLATEFORME.md, D-P23): general-purpose models (street/document text), NOT trained on laser-etched
chip markings (low contrast, reflections); no public, freely usable dataset of chip markings exists to measure
them (the one found is under NDA). Evaluated only on synthetic markings (scripts/plat_31_ocr_check.py). The
alphabet has no "-", "/" or lowercase/uppercase distinction. Needs IC boxes at least ~40 px high in the photo.
"""
from __future__ import annotations

import threading
import time
from pathlib import Path

import cv2
import numpy as np

from pcbdet.common.paths import ROOT

DIR = ROOT / "models/ocr"
DET = DIR / "text_detection_en_ppocrv3_2023may.onnx"
REC = DIR / "text_recognition_CRNN_EN_2021sep.onnx"
VOCAB = list("0123456789abcdefghijklmnopqrstuvwxyz")
MIN_IC_HEIGHT = 40


class MarkingReader:
    name = "markings"

    def __init__(self):
        self.available = DET.exists() and REC.exists()
        self._lock = threading.Lock()
        self._det = self._rec = None

    def info(self) -> dict:
        if not self.available:
            return {"available": False, "reason": "modèles OCR absents de models/ocr/ (voir docs/PLATEFORME.md)"}
        return {"available": True, "experimental": True, "models": "PP-OCRv3 (détection) + CRNN EN (lecture), OpenCV DNN",
                "reason": "expérimental : modèles généraux, non entraînés sur des marquages de puces"}

    def _models(self):
        if self._det is None:
            det = cv2.dnn.TextDetectionModel_DB(cv2.dnn.readNet(str(DET)))
            det.setBinaryThreshold(0.3).setPolygonThreshold(0.5).setMaxCandidates(50).setUnclipRatio(2.0)
            det.setInputParams(1.0 / 255.0, (320, 320), (122.67891434, 116.66876762, 104.00698793), True)
            self._det, self._rec = det, cv2.dnn.readNet(str(REC))
        return self._det, self._rec

    def recognize(self, strip_gray: np.ndarray) -> tuple[str, float]:
        """CRNN + greedy CTC decoding (blank = index 0). Confidence = mean over time steps of the max softmax
        probability: used to choose the orientation of the chip (upside-down text gives low confidence)."""
        _, rec = self._models()
        rec.setInput(cv2.dnn.blobFromImage(strip_gray, 1 / 127.5, (100, 32), 127.5))
        z = rec.forward()[:, 0, :]                                  # (T, 37) logits
        p = np.exp(z - z.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        k = p.argmax(1)
        txt, prev = [], 0
        for c in k:
            if c != prev and c != 0:
                txt.append(VOCAB[c - 1])
            prev = c
        return "".join(txt).upper(), float(p.max(1).mean())

    @staticmethod
    def _straighten(img: np.ndarray, quad: np.ndarray) -> np.ndarray:
        """Warp a detected text quadrilateral (OpenCV order: bl, tl, tr, br) to a horizontal 100x32 strip."""
        q = quad.astype(np.float32)
        M = cv2.getPerspectiveTransform(q, np.array([[0, 31], [0, 0], [99, 0], [99, 31]], np.float32))
        return cv2.warpPerspective(img, M, (100, 32))

    def _read_upright(self, crop: np.ndarray) -> list[dict]:
        det, _ = self._models()
        h, w = crop.shape[:2]
        s = 320 / max(h, w)
        x = cv2.resize(crop, (max(8, int(w * s)), max(8, int(h * s))), interpolation=cv2.INTER_CUBIC)
        pad = np.zeros((320, 320, 3), np.uint8)
        pad[:x.shape[0], :x.shape[1]] = x[:320, :320]
        with self._lock:
            quads, confs = det.detect(pad)
            lines = []
            for q, c in zip(quads, confs):
                q = np.array(q, np.float32)
                qw = np.linalg.norm(q[1] - q[2])
                qh = np.linalg.norm(q[0] - q[1])
                if q.max() <= 0 or qw < qh:          # keep horizontal lines only (the 4 orientations are tried)
                    continue
                txt, conf = self.recognize(cv2.cvtColor(self._straighten(pad, q), cv2.COLOR_BGR2GRAY))
                if len(txt) >= 2:
                    lines.append({"text": txt, "conf": round(conf, 3), "y": round(float(q[:, 1].mean()) / s, 1)})
        lines.sort(key=lambda d: d["y"])
        return lines

    def read_crop(self, crop: np.ndarray) -> list[dict]:
        """Try the 4 orientations of the chip; keep the one whose lines are read with the highest confidence
        (summed over characters, so that reading more text in a plausible way wins)."""
        best, best_score = [], 0.0
        for rot in (None, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180, cv2.ROTATE_90_COUNTERCLOCKWISE):
            im = crop if rot is None else cv2.rotate(crop, rot)
            lines = self._read_upright(im)
            score = sum(l["conf"] ** 4 * len(l["text"]) for l in lines)
            if score > best_score:
                best, best_score = lines, score
                for l in best:
                    l["rotation"] = {None: 0, cv2.ROTATE_90_CLOCKWISE: 90, cv2.ROTATE_180: 180, cv2.ROTATE_90_COUNTERCLOCKWISE: 270}[rot]
        return best

    def __call__(self, img: np.ndarray, components: dict | None, max_ics: int = 12) -> dict:
        if not self.available:
            return {"status": "indisponible", **self.info()}
        t0 = time.perf_counter()
        ics = [it for it in (components or {}).get("items", []) if it["class"] == "ic"]
        if not ics:
            return {"status": "aucun circuit intégré détecté", "items": []}
        ics = sorted(ics, key=lambda it: -(it["box"][2] - it["box"][0]) * (it["box"][3] - it["box"][1]))[:max_ics]
        out = []
        H, W = img.shape[:2]
        for it in ics:
            x1, y1, x2, y2 = it["box"]
            bh = y2 - y1
            if min(bh, x2 - x1) < MIN_IC_HEIGHT:
                out.append({"component_id": it["id"], "box": it["box"], "lines": [], "readable": False,
                            "reason": f"boîtier trop petit sur la photo ({min(bh, x2 - x1):.0f} px < {MIN_IC_HEIGHT} px)"})
                continue
            m = 0.08 * max(bh, x2 - x1)
            crop = img[int(max(0, y1 - m)):int(min(H, y2 + m)), int(max(0, x1 - m)):int(min(W, x2 + m))]
            lines = self.read_crop(crop)
            out.append({"component_id": it["id"], "box": it["box"], "lines": lines, "readable": bool(lines),
                        **({} if lines else {"reason": "aucun texte lisible (résolution, reflets ou marquage absent)"}),
                        "text": " / ".join(l["text"] for l in lines)})
        return {"status": "ok", "experimental": True, "items": out, "n_read": sum(o["readable"] for o in out),
                "timing_s": {"total": round(time.perf_counter() - t0, 3)},
                "caveat": "lecture expérimentale (modèles généraux) : vérifier chaque référence sur le boîtier"}
