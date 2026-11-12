"""Contact sheets: grids of crops around boxes, used for visual verification of labels/taxonomy."""
from __future__ import annotations

import random
from pathlib import Path

import cv2
import numpy as np

from pcbdet.data.records import ImageRecord

_CACHE: dict[str, np.ndarray] = {}


def imread_cached(path: str | Path, max_cache: int = 64) -> np.ndarray:
    key = str(path)
    if key not in _CACHE:
        if len(_CACHE) >= max_cache:
            _CACHE.pop(next(iter(_CACHE)))
        img = cv2.imread(key, cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(key)
        _CACHE[key] = img
    return _CACHE[key]


def crop_with_box(img: np.ndarray, box: list[float], context: float = 3.0, min_side: int = 64,
                  thumb: int = 160, color=(0, 0, 255), label: str | None = None) -> np.ndarray:
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    s = max(max(x2 - x1, y2 - y1) * context, min_side)
    X1, Y1 = int(round(cx - s / 2)), int(round(cy - s / 2))
    X2, Y2 = int(round(cx + s / 2)), int(round(cy + s / 2))
    H, W = img.shape[:2]
    canvas = np.full((Y2 - Y1, X2 - X1, 3), 114, np.uint8)
    sx1, sy1, sx2, sy2 = max(X1, 0), max(Y1, 0), min(X2, W), min(Y2, H)
    if sx2 > sx1 and sy2 > sy1:
        canvas[sy1 - Y1:sy2 - Y1, sx1 - X1:sx2 - X1] = img[sy1:sy2, sx1:sx2]
    f = thumb / max(canvas.shape[:2])
    interp = cv2.INTER_NEAREST if f > 1 else cv2.INTER_AREA
    c = cv2.resize(canvas, (max(1, int(round(canvas.shape[1] * f))), max(1, int(round(canvas.shape[0] * f)))),
                   interpolation=interp)
    bx1, by1 = int(round((x1 - X1) * f)), int(round((y1 - Y1) * f))
    bx2, by2 = int(round((x2 - X1) * f)), int(round((y2 - Y1) * f))
    cv2.rectangle(c, (bx1, by1), (bx2, by2), color, 1)
    out = np.full((thumb, thumb, 3), 30, np.uint8)
    out[:c.shape[0], :c.shape[1]] = c[:thumb, :thumb]
    if label:
        cv2.rectangle(out, (0, thumb - 14), (thumb, thumb), (0, 0, 0), -1)
        cv2.putText(out, label, (2, thumb - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def grid(tiles: list[np.ndarray], ncol: int, title: str | None = None) -> np.ndarray:
    if not tiles:
        tiles = [np.zeros((64, 64, 3), np.uint8)]
    h, w = tiles[0].shape[:2]
    while len(tiles) % ncol:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + ncol]) for i in range(0, len(tiles), ncol)]
    g = np.vstack(rows)
    if title:
        band = np.zeros((26, g.shape[1], 3), np.uint8)
        cv2.putText(band, title, (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        g = np.vstack([band, g])
    return g


def class_sheet(records: list[ImageRecord], cls: str, n: int = 24, ncol: int = 8, seed: int = 0,
                use_src_cls: bool = False, thumb: int = 160, context: float = 3.0, title: str | None = None,
                show_flags: bool = False) -> np.ndarray:
    """Random sample of boxes of one class -> grid of crops (label = size in px [and mm])."""
    items = [(r, b) for r in records for b in r.boxes if (b.src_cls if use_src_cls else b.cls) == cls]
    rng = random.Random(seed)
    sample = rng.sample(items, min(n, len(items)))
    tiles = []
    for r, b in sample:
        img = imread_cached(r.abspath)
        lab = f"{int(b.w)}x{int(b.h)}px"
        if r.px_per_mm:
            lab += f" {np.sqrt(b.w * b.h) / r.px_per_mm:.2f}mm"
        if show_flags and b.flags:
            lab += " " + ",".join(f[:6] for f in b.flags)
        tiles.append(crop_with_box(img, b.xyxy, context=context, thumb=thumb, label=lab))
    return grid(tiles, ncol, title or f"{cls} (n={len(items)})")


def draw_boxes(img: np.ndarray, boxes: list[tuple[list[float], str, tuple[int, int, int]]], thickness: int = 2,
               font_scale: float = 0.5) -> np.ndarray:
    out = img.copy()
    for xyxy, text, color in boxes:
        x1, y1, x2, y2 = (int(round(v)) for v in xyxy)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness)
        if text:
            cv2.putText(out, text, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, max(1, thickness // 2),
                        cv2.LINE_AA)
    return out
