"""Unified annotation records shared by every source and every later stage.

One `ImageRecord` = one image on disk + its boxes (absolute pixel coords, original resolution).
Paths are stored relative to the project root (POSIX style) so the project folder can move.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np

from pcbdet.common.io import read_jsonl, write_jsonl
from pcbdet.common.paths import ROOT


@dataclass
class Box:
    x1: float
    y1: float
    x2: float
    y2: float
    cls: str            # unified class name (after taxonomy mapping)
    src_cls: str        # class name as written by the source dataset
    flags: list[str] = field(default_factory=list)  # cleaning flags, e.g. ["tiny"], ["dropped:dup"]

    @property
    def w(self) -> float:
        return self.x2 - self.x1

    @property
    def h(self) -> float:
        return self.y2 - self.y1

    @property
    def xyxy(self) -> list[float]:
        return [self.x1, self.y1, self.x2, self.y2]

    @property
    def dropped(self) -> bool:
        return any(f.startswith("dropped") for f in self.flags)


@dataclass
class ImageRecord:
    image_id: str               # unique id "<source>/<stem>"
    source: str                 # dspcbsd | pku | deeppcb | pcbdefect | visa ...
    path: str                   # image path relative to project root
    width: int
    height: int
    boxes: list[Box] = field(default_factory=list)
    group: str | None = None    # board / layout / cluster id used for grouped splits
    px_per_mm: float | None = None
    split: str | None = None    # train | val | test (OUR split, not the original one)
    meta: dict = field(default_factory=dict)

    @property
    def abspath(self) -> Path:
        return ROOT / self.path

    def kept_boxes(self) -> list[Box]:
        """Boxes not dropped by the cleaning stage."""
        return [b for b in self.boxes if not b.dropped]

    def boxes_array(self, kept_only: bool = True) -> np.ndarray:
        bs = self.kept_boxes() if kept_only else self.boxes
        return np.array([b.xyxy for b in bs], dtype=float).reshape(-1, 4)

    def classes(self, kept_only: bool = True) -> list[str]:
        bs = self.kept_boxes() if kept_only else self.boxes
        return [b.cls for b in bs]

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "ImageRecord":
        d = dict(d)
        d["boxes"] = [Box(**b) for b in d.get("boxes", [])]
        return ImageRecord(**d)


def rel_to_root(p: str | Path) -> str:
    return Path(p).resolve().relative_to(ROOT).as_posix()


def save_records(records: Iterable[ImageRecord], path: str | Path) -> int:
    return write_jsonl((r.to_dict() for r in records), path)


def load_records(path: str | Path) -> list[ImageRecord]:
    return [ImageRecord.from_dict(d) for d in read_jsonl(path)]
