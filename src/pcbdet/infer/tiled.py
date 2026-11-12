"""Tiled (SAHI-like) inference on images of ANY size.

    original image --(x scale_factor)--> normalised image --(640 px tiles, 20 % overlap)--> detector
    --> boxes back to normalised coords (+tile offset) --> back to original coords (/ scale_factor)
    --> merge duplicates across tiles (greedy NMM with intersection-over-smaller)

The scale factor brings the image to the apparent size the detector was trained on. It comes from:
  - a known calibration (same camera as the training source), or
  - an estimate from the image itself (pcbdet.infer.autoscale), or
  - several factors at once (multi-scale), merged together.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _default_device():
    """PCBDET_DEVICE=cpu forces CPU inference (default: GPU 0 if available)."""
    import os

    import torch

    d = os.environ.get("PCBDET_DEVICE")
    return d if d else (0 if torch.cuda.is_available() else "cpu")

from pcbdet.data.tiling import GRAY, resize, tile_starts
from pcbdet.infer.merge import greedy_merge


@dataclass
class Detections:
    boxes: np.ndarray    # (N,4) xyxy, ORIGINAL image pixels
    scores: np.ndarray   # (N,)
    classes: np.ndarray  # (N,) int

    def __len__(self) -> int:
        return len(self.scores)

    def filter(self, mask: np.ndarray) -> "Detections":
        return Detections(self.boxes[mask], self.scores[mask], self.classes[mask])

    def to_dict(self) -> dict:
        return {"boxes": np.round(self.boxes, 2).tolist(), "scores": np.round(self.scores, 5).tolist(),
                "classes": self.classes.astype(int).tolist()}

    @staticmethod
    def from_dict(d: dict) -> "Detections":
        return Detections(np.array(d["boxes"], float).reshape(-1, 4), np.array(d["scores"], float),
                          np.array(d["classes"], int))

    @staticmethod
    def empty() -> "Detections":
        return Detections(np.zeros((0, 4)), np.zeros(0), np.zeros(0, int))


class TiledPredictor:
    def __init__(self, backend, tile: int = 640, overlap: float = 0.2, conf: float = 0.001,
                 merge_thr: float = 0.5, merge_mode: str = "nmm", merge_metric: str = "ios", max_tiles_per_batch: int = 32,
                 merge_min_ratio: float = 0.8):
        self.backend, self.tile, self.overlap, self.conf = backend, tile, overlap, conf
        # merge_min_ratio=0.8 (D016): only boxes scoring >= 0.8 x the leader are merged into its union;
        # 0.0 reproduces the old (buggy) rule used for every result before 2026-11-11 evening.
        self.merge_thr, self.merge_mode, self.merge_metric, self.merge_min_ratio = merge_thr, merge_mode, merge_metric, merge_min_ratio
        self.max_tiles = max_tiles_per_batch
        self.last_n_tiles = 0

    def tiles_of(self, img: np.ndarray) -> list[tuple[int, int, np.ndarray]]:
        h, w = img.shape[:2]
        out = []
        for y0 in tile_starts(h, self.tile, self.overlap):
            for x0 in tile_starts(w, self.tile, self.overlap):
                crop = img[y0:y0 + self.tile, x0:x0 + self.tile]
                if crop.shape[0] != self.tile or crop.shape[1] != self.tile:  # pad small images / borders
                    t = np.full((self.tile, self.tile, 3), GRAY, np.uint8)
                    t[:crop.shape[0], :crop.shape[1]] = crop
                    crop = t
                out.append((x0, y0, crop))
        return out

    def predict_scaled(self, img: np.ndarray, factor: float) -> Detections:
        """Detections (original coords) for ONE scale factor, before cross-tile merging."""
        im = resize(img, factor)
        h, w = im.shape[:2]
        tiles = self.tiles_of(im)
        self.last_n_tiles += len(tiles)
        B, S, C = [], [], []
        for i in range(0, len(tiles), self.max_tiles):
            chunk = tiles[i:i + self.max_tiles]
            res = self.backend([t for _, _, t in chunk], conf=self.conf)
            for (x0, y0, _), (b, s, c) in zip(chunk, res):
                if len(b) == 0:
                    continue
                b = b.copy()
                b[:, [0, 2]] += x0
                b[:, [1, 3]] += y0
                # drop boxes lying entirely in the gray padding (outside the real image)
                ok = (b[:, 0] < w) & (b[:, 1] < h)
                b[:, [0, 2]] = np.clip(b[:, [0, 2]], 0, w)
                b[:, [1, 3]] = np.clip(b[:, [1, 3]], 0, h)
                B.append(b[ok])
                S.append(s[ok])
                C.append(c[ok])
        if not B:
            return Detections.empty()
        boxes = np.concatenate(B) / factor
        return Detections(boxes, np.concatenate(S), np.concatenate(C))

    def __call__(self, img: np.ndarray, factor: float | list[float] = 1.0) -> Detections:
        self.last_n_tiles = 0
        factors = factor if isinstance(factor, (list, tuple)) else [factor]
        parts = [self.predict_scaled(img, f) for f in factors]
        boxes = np.concatenate([p.boxes for p in parts]) if parts else np.zeros((0, 4))
        scores = np.concatenate([p.scores for p in parts]) if parts else np.zeros(0)
        classes = np.concatenate([p.classes for p in parts]) if parts else np.zeros(0, int)
        if self.merge_mode != "none":
            boxes, scores, classes = greedy_merge(boxes, scores, classes, self.merge_thr, self.merge_metric, self.merge_mode,
                                                   min_ratio=self.merge_min_ratio)
        return Detections(boxes, scores, classes)


class WholeImagePredictor:
    """The 'first attempt' way: give the whole image to Ultralytics, which letterboxes it to imgsz."""

    def __init__(self, weights, imgsz: int = 640, conf: float = 0.001, iou: float = 0.6, device=None, half=True, max_det=300):
        from ultralytics import YOLO

        self.model = YOLO(str(weights))
        self.imgsz, self.conf, self.iou, self.device, self.half, self.max_det = imgsz, conf, iou, (device if device is not None else _default_device()), half, max_det

    def __call__(self, img: np.ndarray, factor: float = 1.0) -> Detections:
        r = self.model.predict(img, imgsz=self.imgsz, conf=self.conf, iou=self.iou, device=self.device,
                               quantize=16 if self.half else 32, max_det=self.max_det, verbose=False)[0]
        b = r.boxes
        return Detections(b.xyxy.cpu().numpy().astype(float), b.conf.cpu().numpy().astype(float),
                          b.cls.cpu().numpy().astype(int))
