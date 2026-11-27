"""Scale normalisation + tiling (sliding window with overlap) + collages for small crops.

Why: a detector sees a fixed-size input (640x640). Shrinking a 3000 px board photo to 640 px makes
small defects a few pixels wide ("resolution collapse"). Instead we (1) rescale every image by a
source-specific factor so that defects have a comparable apparent size, then (2) cut it into
overlapping 640 px tiles, keeping the full resolution. Tiles without defects are kept as negatives.
Small crops (DsPCBSD+, 226 px) are scaled then packed 2x2 into one 640 px "collage" tile.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

GRAY = 114  # same padding value as Ultralytics letterbox


@dataclass
class Tile:
    image: np.ndarray                  # HxWx3 uint8 (tile pixels)
    boxes: np.ndarray                  # (N,4) xyxy in tile coordinates
    classes: list[str]
    meta: dict = field(default_factory=dict)

    @property
    def is_negative(self) -> bool:
        return len(self.boxes) == 0


def resize(img: np.ndarray, factor: float) -> np.ndarray:
    if abs(factor - 1.0) < 1e-6:
        return img
    h, w = img.shape[:2]
    interp = cv2.INTER_AREA if factor < 1 else cv2.INTER_LINEAR
    return cv2.resize(img, (max(1, int(round(w * factor))), max(1, int(round(h * factor)))), interpolation=interp)


def tile_starts(length: int, tile: int, overlap: float) -> list[int]:
    """Start offsets of windows of size `tile` covering [0, length) with the given overlap.
    The last window is flush with the end (so no border strip is ever skipped)."""
    if length <= tile:
        return [0]
    stride = max(1, int(round(tile * (1.0 - overlap))))
    starts = list(range(0, length - tile + 1, stride))
    if starts[-1] + tile < length:
        starts.append(length - tile)
    return starts


def tile_image(img: np.ndarray, boxes: np.ndarray, classes: list[str], tile: int = 640, overlap: float = 0.2,
               min_visible: float = 0.4, min_side_keep: float = 24.0, gray_fragments: bool = True,
               base_meta: dict | None = None) -> list[Tile]:
    """Cut an (already rescaled) image into tiles. Boxes cut by a tile border:
    - kept (clipped) if >= min_visible of their area is inside, or if the visible part is still
      large (both sides >= min_side_keep px and >= 15 % visible);
    - otherwise the visible fragment is painted gray: it is neither a positive nor a false negative
      (an "ignore" region), so the network is not taught that half a defect is background.
    Images smaller than the tile are padded with gray (bottom/right)."""
    h, w = img.shape[:2]
    boxes = np.asarray(boxes, float).reshape(-1, 4)
    areas = np.clip(boxes[:, 2] - boxes[:, 0], 0, None) * np.clip(boxes[:, 3] - boxes[:, 1], 0, None)
    tiles = []
    for y0 in tile_starts(h, tile, overlap):
        for x0 in tile_starts(w, tile, overlap):
            crop = img[y0:y0 + tile, x0:x0 + tile]
            t = np.full((tile, tile, 3), GRAY, np.uint8)
            t[:crop.shape[0], :crop.shape[1]] = crop
            kb, kc = [], []
            for b, c, a in zip(boxes, classes, areas):
                cx1, cy1 = max(b[0], x0), max(b[1], y0)
                cx2, cy2 = min(b[2], x0 + tile, w), min(b[3], y0 + tile, h)
                if cx2 <= cx1 or cy2 <= cy1:
                    continue
                vis = (cx2 - cx1) * (cy2 - cy1) / max(a, 1e-9)
                keep = vis >= min_visible or (vis >= 0.15 and (cx2 - cx1) >= min_side_keep and (cy2 - cy1) >= min_side_keep)
                if keep:
                    kb.append([cx1 - x0, cy1 - y0, cx2 - x0, cy2 - y0])
                    kc.append(c)
                elif gray_fragments:
                    t[int(cy1 - y0):int(np.ceil(cy2 - y0)), int(cx1 - x0):int(np.ceil(cx2 - x0))] = GRAY
            meta = dict(base_meta or {})
            meta.update(x0=x0, y0=y0, img_w=w, img_h=h)
            tiles.append(Tile(t, np.array(kb, float).reshape(-1, 4), kc, meta))
    return tiles


def collage(items: list[tuple[np.ndarray, np.ndarray, list[str], dict]], cell: int = 320, grid: int = 2) -> Tile:
    """Pack up to grid*grid small (already rescaled) images into one (cell*grid)^2 tile."""
    size = cell * grid
    t = np.full((size, size, 3), GRAY, np.uint8)
    all_b, all_c, members = [], [], []
    for k, (img, boxes, classes, meta) in enumerate(items[:grid * grid]):
        gy, gx = divmod(k, grid)
        ox, oy = gx * cell, gy * cell
        h, w = img.shape[:2]
        h2, w2 = min(h, cell), min(w, cell)
        t[oy:oy + h2, ox:ox + w2] = img[:h2, :w2]
        for b, c in zip(np.asarray(boxes, float).reshape(-1, 4), classes):
            bb = [min(b[0], w2) + ox, min(b[1], h2) + oy, min(b[2], w2) + ox, min(b[3], h2) + oy]
            if bb[2] - bb[0] >= 1 and bb[3] - bb[1] >= 1:
                all_b.append(bb)
                all_c.append(c)
        members.append(dict(meta, ox=ox, oy=oy))
    return Tile(t, np.array(all_b, float).reshape(-1, 4), all_c, {"members": members})
