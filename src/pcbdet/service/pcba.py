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


def framing_change(affine, photo_hw, ref_wh) -> dict:
    """Rotation / scale / shift of the board between the photo FRAME and the reference FRAME.

    The affine maps photo pixels to reference pixels; the two images can have different resolutions, and
    PatchCore resizes both to 256 x 256, so what matters is the change in normalised frame coordinates."""
    M = np.asarray(affine, np.float64)
    H, W = photo_hw
    Wr, Hr = ref_wh
    # rotation: in pixels (a resolution change does not alter angles; an anisotropic normalisation would)
    rot = float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))
    # scale of the board relative to the frame: pixel scale x (photo size / reference size)
    scale = float(np.sqrt(abs(np.linalg.det(M[:, :2]))) * np.sqrt((W * H) / (Wr * Hr)))
    cx, cy = M @ np.array([W / 2, H / 2, 1.0])                     # photo centre, in reference pixels
    return {"rotation_deg": rot, "scale": scale, "shift": float(np.hypot(cx / Wr - 0.5, cy / Hr - 0.5))}


def angle_diff(a: float, b: float) -> float:
    """Signed difference a - b of two angles in degrees, in [-180, 180)."""
    return (a - b + 180.0) % 360.0 - 180.0


def nearest_orientation(rot_deg: float, orientations) -> float:
    return min(orientations, key=lambda o: abs(angle_diff(rot_deg, o)))


def reorient(affine, ref_wh, orientation: float) -> np.ndarray:
    """photo -> reference affine, followed by a turn of the reference frame by `orientation` (0 or 180 degrees
    only: a quarter turn would change the frame's aspect ratio). With 180, the straightened photo keeps the
    board upside down, as in the training photos taken in that orientation."""
    M = np.asarray(affine, np.float64)
    if orientation % 360 == 0:
        return M
    assert orientation % 360 == 180, orientation
    Wr, Hr = ref_wh
    R = np.array([[-1.0, 0.0, Wr - 1.0], [0.0, -1.0, Hr - 1.0]])
    return np.hstack([R[:, :2] @ M[:, :2], (R[:, :2] @ M[:, 2] + R[:, 2])[:, None]])


def needs_alignment(affine, photo_hw, ref_wh, max_rot_deg: float = 3.0, max_scale: float = 0.10, max_shift: float = 0.08,
                    orientation: float = 0.0) -> bool:
    """True when the board is clearly rotated, zoomed or off-centre in the photo compared with its reference.

    `orientation` (degrees): an orientation of the board learned by the product (model.json "orientations");
    the rotation is measured from it, so a photo already in a learned orientation is not straightened.

    Deliberately conservative: the deployed thresholds (and the measured AUROC / false-alarm rate) were obtained
    on photos framed by the VisA station, WITHOUT straightening. Photos framed like the reference are left as
    they are, so their behaviour stays the measured one; only clearly different framings are straightened (a
    photo that no product recognises is also retried straightened, see PcbaAnomalyAnalyzer.__call__)."""
    f = framing_change(affine, photo_hw, ref_wh)
    if orientation % 360 == 180:       # the photo centre is mapped through the turned frame
        f = framing_change(reorient(affine, ref_wh, 180), photo_hw, ref_wh)
    return abs(angle_diff(f["rotation_deg"], 0.0)) > max_rot_deg or abs(f["scale"] - 1) > max_scale or f["shift"] > max_shift


def alignment_info(M: np.ndarray, align: dict, photo_hw, forced: bool, orientation: float = 0.0) -> dict:
    f = framing_change(M, photo_hw, align["size"])
    return {"applied": True, "board": align.get("board"), "rotation_deg": round(f["rotation_deg"], 2),
            "scale": round(f["scale"], 3), "shift": round(f["shift"], 3), "orientation_deg": orientation,
            "why": "aucun produit reconnu sans redressement" if forced else "cadrage différent de la référence",
            "note": "photo redressée sur la référence de la carte identifiée avant l'analyse d'anomalies"}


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

    def orientations(self, product: str | None = None) -> list[float]:
        """Orientations of the board learned by a product (model.json "orientations", default [0]: the
        reference's); without a product, those of all products (the product is only known after scoring)."""
        prods = [product] if product in self.products else list(self.products)
        return sorted({float(o) for p in prods for o in self.products[p]["meta"].get("orientations", [0])})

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

    def __call__(self, img: np.ndarray, product: str | None = None, align: dict | None = None, force_align: bool = False,
                 orientation: float | None = None) -> dict:
        """align (optional, from board identification): {"affine": 2x3 photo->reference, "size": [W, H] of the
        reference, "board": name}. PatchCore only knows the framing of its training photos; a rotated or
        zoomed photo of a known board is first warped into the frame of its library reference (which must
        be framed like the training photos), and the zones / map are warped back onto the photo.

        Orientation: some products were photographed in two orientations (VisA pcb1: connector up or down,
        model.json "orientations": [0, 180]). The rotation is measured from the nearest learned orientation,
        and a photo is straightened into that orientation, not always into the reference's: turning a photo
        upside down puts its lighting and shadows where no training photo had them (docs/PLATEFORME.md § 9.8).
        If the product found does not know that orientation, the photo is analysed again aimed at 0°."""
        if not self.available:
            return {"status": "indisponible", **self.info()}
        t0 = time.perf_counter()
        photo = img
        M = None
        target = 0.0
        if align and align.get("affine") is not None:
            if orientation is not None:
                target = float(orientation)
            else:
                rot = framing_change(align["affine"], photo.shape[:2], align["size"])["rotation_deg"]
                target = nearest_orientation(rot, self.orientations(product))
        if align and align.get("affine") is not None and (force_align or needs_alignment(align["affine"], photo.shape[:2], align["size"],
                                                                                         orientation=target)):
            Wr, Hr = (int(v) for v in align["size"])
            M = reorient(align["affine"], (Wr, Hr), target)
            img = cv2.warpAffine(photo, M, (Wr, Hr), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        q, (h, w) = self.features(img)
        cands = [product] if product in self.products else list(self.products)
        dists = {p: nn_dist(q, *self._bank(p)) for p in cands}
        match = self.match_product(dists) if product not in self.products else {"product": product, "candidates": [], "forced": True}
        res = {"status": "ok", "match": match, "timing_s": {}}
        p = match["product"]
        if p is not None and target != 0 and target not in self.orientations(p):
            return self(photo, product, align, force_align, orientation=0.0)    # orientation unknown to this product
        if M is not None:
            res["alignment"] = alignment_info(M, align, photo.shape[:2], force_align, target)
        if p is None and M is None and align and align.get("affine") is not None:
            return self(photo, product, align, force_align=True, orientation=orientation)   # unknown as framed: retry straightened
        if p is None:
            res.update(status="produit inconnu",
                       reason="la photo ne ressemble à aucun produit appris par le module d'anomalies "
                              f"({', '.join(self.products)}) : pas de verdict d'anomalie possible pour cette carte"
                              + (" (même après redressement sur la référence de la carte identifiée)" if M is not None else ""))
            res["timing_s"]["total"] = round(time.perf_counter() - t0, 3)
            return res
        meta = self.products[p]["meta"]
        d = dists[p].reshape(h, w)
        score = float(d.max())
        thr = float(meta["threshold"])
        # anomaly map at the photo size (same post-processing as the evaluation: bilinear + Gaussian blur)
        H, W = photo.shape[:2]
        m256 = cv2.GaussianBlur(cv2.resize(d, (256, 256), interpolation=cv2.INTER_LINEAR), (0, 0), meta.get("sigma", 4.0))
        if M is not None:   # map computed in the reference frame -> back onto the photo (0 outside the board)
            Hr, Wr = img.shape[:2]
            m_ref = cv2.resize(m256, (Wr, Hr), interpolation=cv2.INTER_LINEAR)
            m_ph = cv2.warpAffine(m_ref, M, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            m256 = cv2.resize(m_ph, (256, 256), interpolation=cv2.INTER_AREA)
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
