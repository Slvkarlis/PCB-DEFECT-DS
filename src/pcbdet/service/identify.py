"""Board identification: which known board model / revision is this photo?

Method (no training, CPU, one reference photo per model is enough): local ORB features of the photo
are matched to those of every reference board of the library, and a geometric check (RANSAC partial
affine, the same as pcbdet.reference.registration.coarse_orb) counts the matches that agree with one
rigid placement. A photo of the SAME board design gives hundreds of consistent matches (same tracks,
same pads, same silkscreen); a different design gives only a few random ones.

Why not a learned embedding (DINOv2)? It needs PyTorch and many examples to tell two revisions apart,
while revisions differ by a few tracks: exactly what geometric matching sees. An embedding stays an
option to pre-filter a library of hundreds of boards (docs/PLATEFORME.md, D-P06).

Decision: identified if best inliers >= MIN_INLIERS and >= RATIO x the second best; otherwise
"inconnue" with the candidates listed. The thresholds are starting values to be calibrated on real
photos (see the evaluation section of the documentation).

The library lives in var/boards/<board_id>/ : reference.jpg + board.json (name, revision, notes,
optional BOM).
"""
from __future__ import annotations

import json
import re
import shutil
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from pcbdet.common.paths import ROOT

LIBRARY = ROOT / "var/boards"
WORK = 1024
N_FEATURES = 4000
MIN_INLIERS = 40
RATIO = 1.5


def _features(img: np.ndarray):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    s = WORK / max(g.shape)
    g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    k, d = cv2.ORB_create(N_FEATURES).detectAndCompute(g, None)
    pts = np.float32([p.pt for p in k]) / s if k else np.zeros((0, 2), np.float32)  # full-resolution coords
    return pts, d, s


def match(f1, f2) -> tuple[int, np.ndarray | None]:
    """Consistent matches between two feature sets and the affine test->reference (full resolution)."""
    (p1, d1, _), (p2, d2, _) = f1, f2
    if d1 is None or d2 is None or len(p1) < 10 or len(p2) < 10:
        return 0, None
    m = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(d1, d2)
    if len(m) < 10:
        return 0, None
    a = np.float32([p1[x.queryIdx] for x in m])
    b = np.float32([p2[x.trainIdx] for x in m])
    M, inl = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=3.0 / f1[2], maxIters=5000)
    if M is None:
        return 0, None
    return int(inl.sum()), M


def slug(s: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_-]+", "-", s.strip()).strip("-").lower()
    return s[:60] or "carte"


class BoardLibrary:
    name = "identification"

    def __init__(self, root: Path = LIBRARY):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._cache: dict[str, tuple] = {}
        self._lock = threading.Lock()

    def boards(self) -> list[dict]:
        out = []
        for d in sorted(self.root.iterdir()):
            j = d / "board.json"
            if d.is_dir() and j.exists() and (d / "reference.jpg").exists():
                meta = json.loads(j.read_text(encoding="utf-8"))
                meta["id"] = d.name
                out.append(meta)
        return out

    def get(self, board_id: str) -> dict | None:
        return next((b for b in self.boards() if b["id"] == board_id), None)

    def reference_path(self, board_id: str) -> Path:
        return self.root / board_id / "reference.jpg"

    def add(self, img: np.ndarray, name: str, revision: str = "", notes: str = "", board_type: str = "",
            bom_csv: str | None = None) -> dict:
        bid = slug(f"{name}-{revision}" if revision else name)
        d = self.root / bid
        k = 2
        while d.exists():
            d = self.root / f"{bid}-{k}"
            k += 1
        d.mkdir(parents=True)
        cv2.imwrite(str(d / "reference.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        meta = {"name": name, "revision": revision, "notes": notes, "board_type": board_type,
                "size": [int(img.shape[1]), int(img.shape[0])], "created_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
        if bom_csv:
            (d / "bom.csv").write_text(bom_csv, encoding="utf-8")
            meta["has_bom"] = True
        (d / "board.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        meta["id"] = d.name
        return meta

    def bom(self, board_id: str) -> str | None:
        p = self.root / board_id / "bom.csv"
        return p.read_text(encoding="utf-8") if p.exists() else None

    def delete(self, board_id: str) -> bool:
        d = self.root / board_id
        if not (d.is_dir() and (d / "board.json").exists()) or d.parent != self.root:
            return False
        shutil.rmtree(d)
        self._cache.pop(board_id, None)
        return True

    def _ref_features(self, board_id: str):
        p = self.reference_path(board_id)
        key = (board_id, p.stat().st_mtime)
        c = self._cache.get(board_id)
        if c is None or c[0] != key:
            c = (key, _features(cv2.imread(str(p), cv2.IMREAD_COLOR)))
            self._cache[board_id] = c
        return c[1]

    def identify(self, img: np.ndarray) -> dict:
        boards = self.boards()
        if not boards:
            return {"status": "bibliothèque vide", "identified": None, "candidates": [],
                    "hint": "ajoutez une photo de référence par modèle de carte (onglet Cartes)"}
        t0 = time.perf_counter()
        f = _features(img)
        cands = []
        with self._lock:
            for b in boards:
                inl, M = match(f, self._ref_features(b["id"]))
                cands.append({"id": b["id"], "name": b["name"], "revision": b.get("revision", ""), "inliers": inl,
                              "affine_to_reference": M.round(5).tolist() if M is not None else None})
        cands.sort(key=lambda c: -c["inliers"])
        best = cands[0]
        second = cands[1]["inliers"] if len(cands) > 1 else 0
        ok = best["inliers"] >= MIN_INLIERS and best["inliers"] >= RATIO * max(second, 1)
        conf = "forte" if ok and best["inliers"] >= 3 * MIN_INLIERS else ("moyenne" if ok else "faible")
        return {"status": "ok", "identified": best if ok else None, "confidence": conf,
                "candidates": [{k: v for k, v in c.items() if k != "affine_to_reference"} for c in cands[:5]],
                "rule": f"identifiée si ≥ {MIN_INLIERS} correspondances cohérentes et ≥ {RATIO}× la 2e carte",
                "timing_s": {"total": round(time.perf_counter() - t0, 3)}}
