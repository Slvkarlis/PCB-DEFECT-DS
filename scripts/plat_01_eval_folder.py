"""Evaluate the PLATFORM's bare-PCB defect service on a folder of photos with Pascal VOC XML labels.

Usage
  ./.venv/Scripts/python.exe -I scripts/plat_01_eval_folder.py <folder> [--scale 0.5|auto] [--out reports/platform/eval.json]

For each image: run BareDefectAnalyzer (same model / thresholds as the published pipeline), match its
findings to the XML boxes (same class, greedy by score) at IoU >= 0.1 ("found") and >= 0.5 ("good box"),
count false alarms and measure the time on THIS machine.

It is a SMOKE TEST of the deployed service, not a benchmark: the folder is whatever is at hand, and
PKU boards other than 06 and 11 were used for training (their numbers are optimistic). The reference
metrics remain those of reports/rapport_partie1.md.
"""
from __future__ import annotations

import argparse
import json
import platform
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np

from pcbdet.common.boxes import iou_matrix
from pcbdet.common.paths import ROOT
from pcbdet.service.defects import BareDefectAnalyzer

ALIAS = {"open_circuit": "open", "short": "short", "mouse_bite": "mouse_bite", "spur": "spur",
         "spurious_copper": "spurious_copper", "missing_hole": "missing_hole"}
PKU_TEST_BOARDS = {"06", "11"}


def read_voc(p: Path) -> tuple[np.ndarray, list[str]]:
    root = ET.parse(p).getroot()
    B, C = [], []
    for o in root.iter("object"):
        bb = o.find("bndbox")
        B.append([float(bb.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax")])
        n = o.find("name").text.strip().lower()
        C.append(ALIAS.get(n, n))
    return np.array(B, float).reshape(-1, 4), C


def match(pb, pc, ps, gb, gc, thr) -> int:
    used = set()
    hit = 0
    for i in np.argsort(-np.asarray(ps)):
        if not len(gb):
            break
        ious = iou_matrix(pb[i:i + 1], gb)[0]
        for j in np.argsort(-ious):
            if ious[j] < thr:
                break
            if j not in used and gc[j] == pc[i]:
                used.add(j)
                hit += 1
                break
    return hit


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--scale", default="0.5")
    ap.add_argument("--out", default=str(ROOT / "reports/platform/eval_folder.json"))
    a = ap.parse_args()
    an = BareDefectAnalyzer()
    scale = a.scale if a.scale in ("auto", "multi") else float(a.scale)
    rows = []
    for img_p in sorted(Path(a.folder).glob("*.jpg")):
        xml = img_p.with_suffix(".xml")
        if not xml.exists():
            continue
        gb, gc = read_voc(xml)
        img = cv2.imread(str(img_p), cv2.IMREAD_COLOR)
        t0 = time.perf_counter()
        r = an(img, scale=scale)
        dt = time.perf_counter() - t0
        f = r["findings"]
        pb = np.array([x["box"] for x in f], float).reshape(-1, 4)
        pc = [x["class"] for x in f]
        ps = [x["score"] for x in f]
        h10, h50 = match(pb, pc, ps, gb, gc, 0.1), match(pb, pc, ps, gb, gc, 0.5)
        board = img_p.stem.split("_")[0]
        rows.append(dict(image=img_p.name, board=board, split="test" if board in PKU_TEST_BOARDS else "train/val",
                         gt=len(gb), pred=len(f), found=h10, good_box=h50, false_alarms=len(f) - h10,
                         seconds=round(dt, 2), tiles=r["tiles"], verdict=r["verdict"]["verdict"]))
        print(f"{img_p.name:28s} gt={len(gb)} pred={len(f)} found={h10} good_box={h50} fa={len(f) - h10} {dt:.1f}s")

    def agg(rs):
        g = sum(r["gt"] for r in rs)
        return dict(images=len(rs), defects=g, found=round(sum(r["found"] for r in rs) / g, 4) if g else None,
                    good_box=round(sum(r["good_box"] for r in rs) / g, 4) if g else None,
                    false_alarms_per_image=round(sum(r["false_alarms"] for r in rs) / len(rs), 3) if rs else None,
                    seconds_per_image=round(float(np.mean([r["seconds"] for r in rs])), 2) if rs else None)

    out = {"folder": a.folder, "scale": a.scale, "machine": platform.processor() or platform.machine(),
           "date": time.strftime("%Y-%m-%d %H:%M"), "all": agg(rows),
           "test_boards_only": agg([r for r in rows if r["split"] == "test"]), "rows": rows,
           "warning": "smoke test, not a benchmark: boards other than PKU 06/11 were seen in training"}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("all", "test_boards_only")}, indent=1))


if __name__ == "__main__":
    main()
