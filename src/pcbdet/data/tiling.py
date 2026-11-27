"""Tiling: cut a (rescaled) board image into fixed-size tiles, and pack small crops into collages.

RECONSTRUCTED on 2026-11-27. The original module was never committed: the `.gitignore` rule `data/`
also matched `src/pcbdet/data/`. Rebuilt from its callers, `tests/test_tiling.py`, the standalone
copy in the old webapp (`webapp/app.py`) and `configs/data_p1.yaml`. The inference functions
(`GRAY`, `resize`, `tile_starts`) are identical to the webapp copy that served the published results.
`tile_image` / `collage` follow the documented behaviour (min_visible, graying of small fragments,
2x2 collages); a tile set regenerated with them may differ in details from the original
`p1_tiles_v1`, which is not on this machine anyway.

    tile_starts(L)  : window starts covering [0, L) with `overlap`, last window clamped to the border
    tile_image()    : boxes cut by a tile border are kept if >= min_visible of their area is inside,
                      otherwise the visible fragment is painted GRAY (neither a defect nor background)
    collage()       : grid x grid cells of `cell` px, boxes offset into the collage
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

GRAY = 114  # Ultralytics letterbox gray: padding and "ignore" regions


@dataclass
class Tile:
    image: np.ndarray                       # (tile, tile, 3) BGR uint8
    boxes: np.ndarray                       # (N, 4) xyxy in tile pixels
    classes: list = field(default_factory=list)
    meta: dict = field(default_factory=dict)


def resize(img: np.ndarray, f: float) -> np.ndarray:
    """Rescale by factor f (INTER_AREA when shrinking, INTER_LINEAR when enlarging)."""
    if abs(f - 1.0) < 1e-6:
        return img
    h, w = img.shape[:2]
    return cv2.resize(img, (max(1, round(w * f)), max(1, round(h * f))),
                      interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_LINEAR)


def tile_starts(n: int, tile: int = 640, overlap: float = 0.2) -> list[int]:
    """Start offsets of windows of size `tile` covering a length n (stride = tile x (1 - overlap))."""
    if n <= tile:
        return [0]
    stride = max(1, int(round(tile * (1 - overlap))))
    s = list(range(0, n - tile, stride))
    if s[-1] != n - tile:
        s.append(n - tile)
    return s


def _pad(crop: np.ndarray, tile: int) -> np.ndarray:
    if crop.shape[0] == tile and crop.shape[1] == tile:
        return crop.copy()
    t = np.full((tile, tile, 3), GRAY, np.uint8)
    t[:crop.shape[0], :crop.shape[1]] = crop
    return t


def tile_image(img: np.ndarray, boxes: np.ndarray, classes: list, tile: int = 640, overlap: float = 0.2,
               min_visible: float = 0.4, base_meta: dict | None = None) -> list[Tile]:
    """All tiles of an image with their boxes (tile coordinates).

    A box crossing the tile border is kept (clipped) when at least `min_visible` of its area lies in
    the tile; a smaller fragment is painted GRAY so that the model is neither told "defect" nor
    "background" for a piece it cannot recognise."""
    boxes = np.asarray(boxes, float).reshape(-1, 4)
    h, w = img.shape[:2]
    out = []
    for y0 in tile_starts(h, tile, overlap):
        for x0 in tile_starts(w, tile, overlap):
            t = _pad(img[y0:y0 + tile, x0:x0 + tile], tile)
            kb, kc = [], []
            if len(boxes):
                b = boxes - np.array([x0, y0, x0, y0], float)
                full = np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)
                c = np.stack([np.clip(b[:, 0], 0, tile), np.clip(b[:, 1], 0, tile),
                              np.clip(b[:, 2], 0, tile), np.clip(b[:, 3], 0, tile)], 1)
                vis = np.clip(c[:, 2] - c[:, 0], 0, None) * np.clip(c[:, 3] - c[:, 1], 0, None)
                for i in np.where(vis > 0)[0]:
                    if full[i] > 0 and vis[i] / full[i] >= min_visible:
                        kb.append(c[i])
                        kc.append(classes[i])
                    else:
                        x1, y1, x2, y2 = (int(round(v)) for v in c[i])
                        t[y1:y2, x1:x2] = GRAY
            meta = dict(base_meta or {})
            meta.update(x0=int(x0), y0=int(y0))
            out.append(Tile(t, np.array(kb, float).reshape(-1, 4), kc, meta))
    return out


def collage(items: list[tuple], cell: int = 320, grid: int = 2) -> Tile:
    """Pack up to grid x grid crops (image, boxes, classes, meta) row by row into one tile."""
    size = cell * grid
    canvas = np.full((size, size, 3), GRAY, np.uint8)
    B, C, members = [], [], []
    for k, (im, bx, cl, meta) in enumerate(items[:grid * grid]):
        r, q = divmod(k, grid)
        ox, oy = q * cell, r * cell
        im = im[:cell, :cell]
        canvas[oy:oy + im.shape[0], ox:ox + im.shape[1]] = im
        bx = np.asarray(bx, float).reshape(-1, 4)
        if len(bx):
            bx = np.clip(bx, 0, cell) + np.array([ox, oy, ox, oy], float)
            B.append(bx)
            C.extend(cl)
        members.append(dict(meta or {}, x0=ox, y0=oy))
    boxes = np.concatenate(B) if B else np.zeros((0, 4))
    return Tile(canvas, boxes, C, {"members": members, "x0": 0, "y0": 0})
