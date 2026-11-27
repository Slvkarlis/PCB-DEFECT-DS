"""Anomaly detection on ASSEMBLED boards (PCBA) — unsupervised, per known product.

Method: PatchCore (Roth et al., CVPR 2022), WideResNet50 layer2+3 features at 256x256, memory bank =
1 % coreset of the patches of the product's NORMAL photos (trained on Colab, notebook
colab/NB11_anomalies_pcba.ipynb, script scripts/plat_20_pcba_anomaly.py). On this CPU-only platform:
  * the backbone runs in ONNX Runtime (models/pcba/pcba_backbone.onnx, shared by all products);
  * the memory bank of each product is a small numpy array (models/pcba/<product>/bank.npy).

Important limit (docs/PLATEFORME.md): an unsupervised model only knows what ONE product looks like when
it is normal. The products available are the four VisA boards pcb1..pcb4. A photo is first matched to a
product (median patch distance to each memory bank, compared with the distances measured for the
other products' photos); a board that matches none is reported "produit inconnu" and no anomaly
verdict is given. The anomaly map shows WHERE the photo differs from normal, not WHAT the defect is.
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from pcbdet.common.paths import ROOT

DIR = ROOT / "models/pcba"
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def nn_dist(q: np.ndarray, bank: np.ndarray, bank_sq: np.ndarray, chunk: int = 512) -> np.ndarray:
    """Euclidean distance of each query row to its nearest bank row (float32, chunked)."""
    out = np.empty(len(q), np.float32)
    for i in range(0, len(q), chunk):
        qq = q[i:i + chunk]
        d2 = (qq * qq).sum(1, keepdims=True) - 2.0 * qq @ bank.T + bank_sq[None, :]
        out[i:i + chunk] = np.sqrt(np.maximum(d2.min(1), 0.0))
    return out


class PcbaAnomalyAnalyzer:
    name = "pcba_anomaly"

    def __init__(self, root: str | Path = DIR, threads: int | None = None):
        self.root = Path(root)
        self.backbone_path = self.root / "pcba_backbone.onnx"
        self.products = {}
        if self.backbone_path.exists():
            for d in sorted(self.root.iterdir()):
                if d.is_dir() and (d / "bank.npy").exists() and (d / "model.json").exists():
                    self.products[d.name] = {"dir": d, "meta": json.loads((d / "model.json").read_text(encoding="utf-8"))}
        self.available = bool(self.products)
        self.threads = threads
        self._sess = None
        self._banks: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._lock = threading.Lock()

    def info(self) -> dict:
        if not self.available:
            return {"available": False, "reason": "modèles d'anomalies PCBA absents (notebook colab/NB11_anomalies_pcba.ipynb, "
                                                  "puis scripts/plat_23_install_pcba.py)"}
        return {"available": True, "method": "PatchCore (WideResNet50, coreset 1 %), non supervisé",
                "products": {k: {"threshold": v["meta"]["threshold"], "metrics_half_B": v["meta"]["metrics"].get("half_B")}
                             for k, v in self.products.items()}}

    def _session(self):
        if self._sess is None:
            import onnxruntime as ort
            so = ort.SessionOptions()
            if self.threads:
                so.intra_op_num_threads = self.threads
            self._sess = ort.InferenceSession(str(self.backbone_path), so, providers=["CPUExecutionProvider"])
        return self._sess

    def _bank(self, product: str):
        if product not in self._banks:
            b = np.load(self.products[product]["dir"] / "bank.npy").astype(np.float32)
            self._banks[product] = (b, (b * b).sum(1))
        return self._banks[product]

    def features(self, img: np.ndarray) -> tuple[np.ndarray, tuple[int, int]]:
        x = cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA)[:, :, ::-1].astype(np.float32) / 255.0
        x = ((x - MEAN) / STD).transpose(2, 0, 1)[None].copy()
        with self._lock:
            f = self._session().run(None, {"image": x})[0][0]          # (C, h, w)
        c, h, w = f.shape
        return f.reshape(c, -1).T.copy(), (h, w)

    def match_product(self, dists: dict[str, np.ndarray]) -> dict:
        """Choose the product whose memory bank explains the photo best.

        Rule (thresholds measured on Colab, model.json): the photo belongs to product P if its median patch
        distance to P's bank is below the midpoint between P's normal photos (95th percentile) and the
        closest OTHER product's photos. Otherwise the board is unknown to the anomaly module."""
        rows = []
        for p, d in dists.items():
            m = self.products[p]["meta"]
            med = float(np.median(d))
            normal95 = m.get("patch_median_normal_A", [None, None, None])[1]
            others = list((m.get("patch_median_other_products_min") or {}).values())
            limit = None
            if normal95 is not None and others:
                limit = (normal95 + min(others)) / 2
            rows.append({"product": p, "median_patch_distance": round(med, 4), "limit": None if limit is None else round(limit, 4),
                         "match": limit is None or med <= limit})
        rows.sort(key=lambda r: r["median_patch_distance"])
        best = rows[0] if rows and rows[0]["match"] else None
        return {"product": best["product"] if best else None, "candidates": rows}

    def __call__(self, img: np.ndarray, product: str | None = None) -> dict:
        if not self.available:
            return {"status": "indisponible", **self.info()}
        t0 = time.perf_counter()
        q, (h, w) = self.features(img)
        cands = [product] if product in self.products else list(self.products)
        dists = {p: nn_dist(q, *self._bank(p)) for p in cands}
        match = self.match_product(dists) if product not in self.products else {"product": product, "candidates": [], "forced": True}
        res = {"status": "ok", "match": match, "timing_s": {}}
        p = match["product"]
        if p is None:
            res.update(status="produit inconnu",
                       reason="la photo ne ressemble à aucun produit appris par le module d'anomalies "
                              f"({', '.join(self.products)}) : pas de verdict d'anomalie possible pour cette carte")
            res["timing_s"]["total"] = round(time.perf_counter() - t0, 3)
            return res
        meta = self.products[p]["meta"]
        d = dists[p].reshape(h, w)
        score = float(d.max())
        thr = float(meta["threshold"])
        # anomaly map at the photo size (same post-processing as the evaluation: bilinear + Gaussian blur)
        H, W = img.shape[:2]
        m256 = cv2.GaussianBlur(cv2.resize(d, (256, 256), interpolation=cv2.INTER_LINEAR), (0, 0), meta.get("sigma", 4.0))
        regions = []
        if score >= thr:
            mask = (m256 >= thr).astype(np.uint8)
            n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
            for k in range(1, n):
                x, y, bw, bh, area = stats[k]
                peak = float(m256[lab == k].max())
                regions.append({"box": [round(x * W / 256, 1), round(y * H / 256, 1), round((x + bw) * W / 256, 1), round((y + bh) * H / 256, 1)],
                                "peak": round(peak, 4), "area_pct": round(100 * area / (256 * 256), 2)})
            regions.sort(key=lambda r: -r["peak"])
            for i, r in enumerate(regions):
                r["id"] = i + 1
        ratio = score / thr
        res.update(product=p, score=round(score, 4), threshold=round(thr, 4), ratio=round(ratio, 3),
                   anomalous=bool(score >= thr), regions=regions[:10],
                   map=np.round(m256[::4, ::4] / thr, 3).tolist(),            # 64x64, in threshold units (for display)
                   metrics=meta.get("metrics", {}),
                   threshold_rule=meta.get("threshold_rule", ""))
        if score >= thr:
            res["verdict"] = {"verdict": "À VÉRIFIER",
                              "reason": f"anomalie détectée sur le produit {p} (score {score:.2f} ≥ seuil {thr:.2f}, "
                                        f"{len(regions)} zone(s))",
                              "counts": {}, "caveat": "détection non supervisée : la zone diffère des cartes normales "
                                                      "apprises ; la nature du défaut doit être confirmée visuellement."}
        else:
            res["verdict"] = {"verdict": "CONFORME", "reason": f"aucune anomalie sur le produit {p} (score {score:.2f} < seuil {thr:.2f})",
                              "counts": {}, "caveat": "seuil réglé pour ≈ 5 % de fausses alarmes sur des cartes normales ; "
                                                      "les très petits défauts peuvent passer inaperçus."}
        res["timing_s"]["total"] = round(time.perf_counter() - t0, 3)
        return res
