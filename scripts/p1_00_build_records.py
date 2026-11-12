"""Step 0 (Part 1): read every raw source and write unified records (no mapping, no cleaning yet).

Output: data/interim/records_raw_<source>.jsonl
Run:    ./.venv/Scripts/python.exe -I scripts/p1_00_build_records.py
"""
from __future__ import annotations

import collections

from pcbdet.common.paths import INTERIM, ROOT
from pcbdet.data.records import save_records
from pcbdet.data.sources import LOADERS, RAW_DIRS


def main() -> None:
    for name, loader in LOADERS.items():
        recs = loader(ROOT / RAW_DIRS[name])
        n = save_records(recs, INTERIM / f"records_raw_{name}.jsonl")
        nboxes = sum(len(r.boxes) for r in recs)
        cls = collections.Counter(b.src_cls for r in recs for b in r.boxes)
        print(f"{name:10s} images={n:6d} boxes={nboxes:6d} groups={len({r.group for r in recs})} classes={dict(cls)}")


if __name__ == "__main__":
    main()
