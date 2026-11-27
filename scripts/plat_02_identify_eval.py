"""Board identification check on real PKU photos (6 different board designs).

Library: one photo per board (the first one found). Queries: every OTHER photo of a known board,
each also rotated / rescaled / cropped (to imitate a new shot), plus photos of boards that are NOT in
the library (must answer "inconnue").

Limit (stated in the output): PKU photos of one board are the same shot with defects pasted in, so
"other photo of the same board" is easier than a real second shot; the geometric transforms and the
cross-board rejection are what this test really measures.

Usage: ./.venv/Scripts/python.exe -I scripts/plat_02_identify_eval.py <folder> [<folder> ...]
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

from pcbdet.common.paths import ROOT
from pcbdet.service.identify import BoardLibrary


def variants(img: np.ndarray) -> dict[str, np.ndarray]:
    h, w = img.shape[:2]
    out = {"original": img}
    M = cv2.getRotationMatrix2D((w / 2, h / 2), 8, 0.7)
    out["rot8_x0.7"] = cv2.warpAffine(img, M, (w, h), borderValue=(30, 30, 30))
    out["rot180"] = cv2.rotate(img, cv2.ROTATE_180)
    out["x0.35"] = cv2.resize(img, None, fx=0.35, fy=0.35, interpolation=cv2.INTER_AREA)
    out["crop70"] = img[int(h * .15):int(h * .85), int(w * .15):int(w * .85)]
    out["dark_blur"] = cv2.GaussianBlur((img * 0.6).astype(np.uint8), (5, 5), 0)
    return out


def main() -> None:
    folders = [Path(p) for p in sys.argv[1:]]
    photos = {}
    for f in folders:
        for p in sorted(f.glob("*.jpg")):
            photos.setdefault(p.name, p)
    by_board: dict[str, list[Path]] = {}
    for name, p in sorted(photos.items()):
        by_board.setdefault(name.split("_")[0], []).append(p)
    boards = sorted(by_board)
    known, unknown = boards[: max(1, len(boards) - 2)], boards[max(1, len(boards) - 2):]
    lib = BoardLibrary(Path(tempfile.mkdtemp()) / "boards")
    for b in known:
        lib.add(cv2.imread(str(by_board[b][0])), f"PKU {b}")
    rows = []
    for b in boards:
        queries = by_board[b][1:] if b in known else by_board[b]
        for q in queries:
            for vname, img in variants(cv2.imread(str(q))).items():
                t0 = time.perf_counter()
                r = lib.identify(img)
                dt = time.perf_counter() - t0
                got = r["identified"]["name"].split()[-1] if r["identified"] else None
                truth = b if b in known else None
                c = r["candidates"]
                rows.append(dict(query=q.name, variant=vname, truth=truth, got=got, ok=got == truth,
                                 best=c[0]["inliers"], second=c[1]["inliers"] if len(c) > 1 else 0, seconds=round(dt, 2)))
                print(f"{q.name:28s} {vname:10s} truth={truth} got={got} best={c[0]['inliers']:4d} 2nd={rows[-1]['second']:3d} {'OK' if got == truth else 'ERREUR'}")
    k = [r for r in rows if r["truth"]]
    u = [r for r in rows if not r["truth"]]
    summary = {"library_boards": known, "unknown_boards": unknown,
               "known_queries": len(k), "known_correct": sum(r["ok"] for r in k),
               "unknown_queries": len(u), "unknown_correctly_rejected": sum(r["ok"] for r in u),
               "wrong_board_given": sum(1 for r in rows if r["got"] and r["got"] != r["truth"]),
               "seconds_per_query": round(float(np.mean([r["seconds"] for r in rows])), 2),
               "min_inliers_correct": min((r["best"] for r in k if r["ok"]), default=None),
               "max_best_inliers_unknown": max((r["best"] for r in u), default=None),
               "warning": "PKU: photos of one board share the same shot (defects pasted), see docstring"}
    out = ROOT / "reports/platform/identify_eval_pku.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
