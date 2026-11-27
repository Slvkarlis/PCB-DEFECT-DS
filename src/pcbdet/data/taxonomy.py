"""Unified taxonomy: maps every source class onto the shared class list of configs/taxonomy.yaml."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from pcbdet.common.io import read_yaml
from pcbdet.common.paths import CONFIGS
from pcbdet.data.records import ImageRecord


@dataclass
class Taxonomy:
    classes: list[str]
    mapping: dict[str, dict[str, str]]
    annotated: dict[str, list[str]]
    shared: list[str]

    @staticmethod
    def load(path: str | Path = CONFIGS / "taxonomy.yaml") -> "Taxonomy":
        d = read_yaml(path)
        return Taxonomy(d["classes"], d["mapping"], d["annotated_classes"], d["shared_classes"])

    @property
    def index(self) -> dict[str, int]:
        return {c: i for i, c in enumerate(self.classes)}

    def apply(self, records: list[ImageRecord]) -> list[ImageRecord]:
        """Set Box.cls from Box.src_cls (in place). Unknown source classes raise."""
        for r in records:
            m = self.mapping[r.source]
            for b in r.boxes:
                if b.src_cls not in m:
                    raise KeyError(f"{r.source}: class {b.src_cls!r} missing from taxonomy mapping")
                b.cls = m[b.src_cls]
        return records
