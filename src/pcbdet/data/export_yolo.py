"""Write tiles in Ultralytics YOLO format + a manifest, and build training lists.

Layout:  <out>/images/<split>/<tile_id>.jpg
         <out>/labels/<split>/<tile_id>.txt     (class cx cy w h, normalised)
         <out>/manifest.csv                      (one row per tile)
         <out>/list_<name>.txt                   ("./images/..." paths, read by Ultralytics)
"""
from __future__ import annotations

import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from pcbdet.common.boxes import xyxy_to_cxcywh_norm
from pcbdet.common.io import write_yaml
from pcbdet.data.tiling import Tile


def write_tile(tile: Tile, tile_id: str, split: str, out: Path, class_index: dict[str, int], quality: int = 95) -> dict:
    img_p = out / "images" / split / f"{tile_id}.jpg"
    lab_p = out / "labels" / split / f"{tile_id}.txt"
    img_p.parent.mkdir(parents=True, exist_ok=True)
    lab_p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(img_p), tile.image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    h, w = tile.image.shape[:2]
    lines = []
    if len(tile.boxes):
        nb = xyxy_to_cxcywh_norm(tile.boxes, w, h)
        for (cx, cy, bw, bh), c in zip(nb, tile.classes):
            lines.append(f"{class_index[c]} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    lab_p.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return {"tile_id": tile_id, "split": split, "path": f"./images/{split}/{tile_id}.jpg", "n_boxes": len(lines),
            "negative": len(lines) == 0, "classes": "|".join(sorted(set(tile.classes)))}


def build_list(manifest: pd.DataFrame, split: str, neg_ratio: float | None, seed: int,
               sources: list[str] | None = None) -> list[str]:
    """All positive tiles of `split` + a random subset of negatives so that negatives make up
    `neg_ratio` of the list (None = keep every negative). Negatives are sampled proportionally to
    what each source offers."""
    m = manifest[manifest.split == split]
    if sources is not None:
        m = m[m.source.isin(sources)]
    pos = m[~m.negative]
    neg = m[m.negative]
    if neg_ratio is None:
        chosen = neg
    else:
        n_neg = int(round(neg_ratio / max(1e-9, 1 - neg_ratio) * len(pos))) if neg_ratio < 1 else len(neg)
        n_neg = min(n_neg, len(neg))
        chosen = neg.sample(n=n_neg, random_state=seed) if n_neg > 0 else neg.iloc[:0]
    paths = list(pos.path) + list(chosen.path)
    random.Random(seed).shuffle(paths)
    return paths


def write_list(paths: list[str], out: Path, name: str) -> Path:
    # Lists live at the dataset ROOT: Ultralytics resolves "./" entries relative to the list's folder.
    p = out / f"list_{name}.txt"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(paths) + "\n", encoding="utf-8")
    return p


def write_data_yaml(out: Path, train_list: str, val_list: str, names: list[str], yaml_path: Path) -> Path:
    write_yaml({"path": str(out.resolve()).replace("\\", "/"), "train": train_list, "val": val_list,
                "names": {i: n for i, n in enumerate(names)}}, yaml_path)
    return yaml_path


def stats_table(manifest: pd.DataFrame) -> pd.DataFrame:
    g = manifest.groupby(["split", "source"])
    return pd.DataFrame({"tiles": g.size(), "positive": g.negative.apply(lambda s: int((~s).sum())),
                         "negative": g.negative.apply(lambda s: int(s.sum())), "boxes": g.n_boxes.sum()})


__all__ = ["write_tile", "build_list", "write_list", "write_data_yaml", "stats_table", "np"]
