"""Supervised PCBA anomaly segmentation at inference: tiled YOLO-seg -> full-image probability map.

Each predicted instance mask is weighted by its confidence and pasted (pixel-wise max) into a map of
the whole (rescaled) image; the image score is the highest instance confidence. The output has the
same form as the unsupervised methods (score + map), so the three approaches can be compared and
fused with the same code.
"""
from __future__ import annotations

import cv2
import numpy as np


def _default_device():
    """PCBDET_DEVICE=cpu forces CPU inference (default: GPU 0 if available)."""
    import os

    import torch

    d = os.environ.get("PCBDET_DEVICE")
    return d if d else (0 if torch.cuda.is_available() else "cpu")

from pcbdet.data.tiling import GRAY, resize, tile_starts


class TiledSegmenter:
    def __init__(self, weights, factor: float = 0.75, tile: int = 640, overlap: float = 0.2, conf: float = 0.01,
                 device=None, batch: int = 8):
        from ultralytics import YOLO

        self.model = YOLO(str(weights))
        self.factor, self.tile, self.overlap, self.conf, self.device, self.batch = factor, tile, overlap, conf, (device if device is not None else _default_device()), batch

    def __call__(self, img: np.ndarray) -> tuple[float, np.ndarray, list]:
        im = resize(img, self.factor)
        H, W = im.shape[:2]
        prob = np.zeros((H, W), np.float32)
        tiles = []
        for y0 in tile_starts(H, self.tile, self.overlap):
            for x0 in tile_starts(W, self.tile, self.overlap):
                t = np.full((self.tile, self.tile, 3), GRAY, np.uint8)
                c = im[y0:y0 + self.tile, x0:x0 + self.tile]
                t[:c.shape[0], :c.shape[1]] = c
                tiles.append((x0, y0, t))
        score, inst = 0.0, []
        for i in range(0, len(tiles), self.batch):
            chunk = tiles[i:i + self.batch]
            res = self.model.predict([t for _, _, t in chunk], imgsz=self.tile, conf=self.conf, retina_masks=True,
                                     device=self.device, verbose=False)
            for (x0, y0, _), r in zip(chunk, res):
                if r.masks is None or len(r.boxes) == 0:
                    continue
                ms = r.masks.data.cpu().numpy()  # (n, tile, tile)
                cs = r.boxes.conf.cpu().numpy()
                bs = r.boxes.xyxy.cpu().numpy()
                for m, c, b in zip(ms, cs, bs):
                    h2, w2 = min(self.tile, H - y0), min(self.tile, W - x0)
                    region = prob[y0:y0 + h2, x0:x0 + w2]
                    np.maximum(region, (m[:h2, :w2] > 0.5) * float(c), out=region)
                    score = max(score, float(c))
                    inst.append(([(b[0] + x0) / self.factor, (b[1] + y0) / self.factor, (b[2] + x0) / self.factor,
                                  (b[3] + y0) / self.factor], float(c)))
        full = cv2.resize(prob, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
        return score, full, inst
