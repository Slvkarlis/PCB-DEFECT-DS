"""Straightening tolerance PER PRODUCT, chosen on VisA half A, checked on half B (D-P25 follow-up, CPU only).

Problem (docs/PLATEFORME.md § 9.8): the deployed policy straightens a photo when the identification affine shows a
rotation > 3°, a scale change > 10 % or a shift > 8 % of the frame. On half B it straightened 64 / 98 pcb1 station
photos and their false alarms went from 6 % to 34 %; thresholds re-chosen for straightened photos did not help
(scripts/plat_27_pcba_aligned_thresholds.py). Here only the TOLERANCE changes: the thresholds and the models stay
as deployed, nothing is retrained.

Protocol (declared before looking at half B):
- half A (seed 1611, same random reframing as plat_27): each photo, as photographed ("station") and reframed
  ("recadrée"), is scored twice: without straightening and straightened on the identified reference (forced),
  and its framing change (rotation, scale, shift) is stored;
- for each product and each tolerance of a small grid (only tolerances at least as loose as the deployed one), the
  deployed decision rule is simulated: straighten if the framing exceeds the tolerance, or if the plain photo is
  not recognised as any product; the tolerance kept is the one with the best recall - false-alarm rate on half A
  (both variants; a photo not judged as its own product counts as missed and as no alarm); ties -> the tightest;
- half B: the framing change is recomputed (identification only) and the decision rule replayed from the scores
  saved by plat_26 (reports/platform/pcba/alignment_halfB.json): with tolerances at least as loose as the deployed
  one, every photo straightened by the new rule was already straightened there, so no rescoring is needed.

Result (01/12, docs/PLATEFORME.md § 9.8): only pcb1 changes (no rotation limit); it led to the real cause, the two
orientations of pcb1 (scripts/plat_29_pcba_orientations.py). Nothing deployed.

Run: ./.venv/Scripts/python.exe -I scripts/plat_28_pcba_alignment_tolerance.py [--limit N]
(half A ≈ 1 h 30 on the 2-core CPU, resumable; half B ≈ 10 min). Output: reports/platform/pcba/alignment_tolerance.json
"""
from __future__ import annotations

import argparse
import importlib.util
import itertools
import json
import math
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

from pcbdet.common.paths import ROOT
from pcbdet.service.identify import BoardLibrary
from pcbdet.service.pcba import PcbaAnomalyAnalyzer, framing_change

_spec = importlib.util.spec_from_file_location("plat26", ROOT / "scripts/plat_26_pcba_alignment_halfB.py")
plat26 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(plat26)

PRODUCTS = plat26.PRODUCTS
HALF = {"A": (ROOT / "data/raw/visa_moitie_A", 1611), "B": (ROOT / "data/raw/visa_moitie_B", 2611)}
DEPLOYED = (3.0, 0.10, 0.08)
GRID = list(itertools.product([3.0, 6.0, 12.0, 30.0, math.inf], [0.10, 0.20, math.inf], [0.08, 0.16, math.inf]))


def library() -> BoardLibrary:
    lib = BoardLibrary(Path(tempfile.mkdtemp(prefix="pcba_tol_")) / "boards")
    for p in PRODUCTS:
        lib.add(cv2.imread(str(ROOT / f"models/pcba/{p}/reference.jpg")), f"VisA {p}", board_type="assembled")
    return lib


def framing(lib: BoardLibrary, im: np.ndarray):
    b = lib.identify(im).get("identified")
    if not b or b.get("affine_to_reference") is None:
        return None, None
    align = {"affine": b["affine_to_reference"], "size": lib.get(b["id"])["size"], "board": b["name"]}
    f = framing_change(align["affine"], im.shape[:2], align["size"])
    return align, {k: round(v, 4) for k, v in f.items()}


def short(r: dict | None) -> dict | None:
    return None if r is None else {"status": r["status"], "product": r.get("product"), "score": r.get("score")}


def walk(half: str, limit: int, progress: Path, work) -> list[dict]:
    """Same item order and random reframing as plat_26 / plat_27; resumable through `progress`."""
    dest, seed = HALF[half]
    items = json.loads((dest / "items.json").read_text())
    rng = np.random.default_rng(seed)
    done: dict[str, list[dict]] = {}
    if not limit and progress.exists():
        for line in progress.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done.setdefault(r["file"], []).append(r)
        done = {f: rs for f, rs in done.items() if len(rs) == 2}
        print(f"moitié {half} : reprise, {len(done)} images déjà faites", flush=True)
    rows, t0, seen = [], time.perf_counter(), {}
    for rel, cat, label in items:
        k = (cat, label)
        seen[k] = seen.get(k, 0) + 1
        if limit and seen[k] > limit:
            continue
        img = cv2.imread(str(dest / cat / label / Path(rel).name))
        assert img is not None, rel
        tr, params = plat26.reframe(img, rng)
        key = f"{cat}/{label}/{Path(rel).name}"
        if key in done:
            rows.extend(done[key])
            continue
        for variant, im in (("station", img), ("recadrée", tr)):
            rows.append({"file": key, "product": cat, "label": label, "variant": variant, **work(im)})
        if not limit:
            with progress.open("a", encoding="utf-8") as fh:
                for r in rows[-2:]:
                    fh.write(json.dumps(r, ensure_ascii=False, default=float) + "\n")
        n = len(rows) // 2
        if n % 20 == 0:
            print(f"moitié {half} : {n}/{len(items)} images, {time.perf_counter() - t0:.0f} s", flush=True)
    return rows


def needs(f: dict | None, tol) -> bool:
    if f is None:
        return False
    r, s, sh = tol
    return abs(f["rotation_deg"]) > r or abs(f["scale"] - 1) > s or f["shift"] > sh


def decide(row: dict, tol) -> dict | None:
    """Deployed decision rule (PcbaAnomalyAnalyzer.__call__) with tolerance `tol`."""
    if row["framing"] is None:                 # board not identified: no straightening possible
        return row["plain"]
    if needs(row["framing"], tol):
        return row["straightened"]
    if row["plain"]["product"] is None:        # unknown as framed: retried straightened
        return row["straightened"]
    return row["plain"]


def metrics(rows: list[dict], tol, thr: dict) -> dict:
    an = no = tp = fp = judged = aligned = 0
    for r in rows:
        d = decide(r, tol)
        ok = d is not None and d["status"] == "ok" and d["product"] == r["product"]
        flag = ok and d["score"] >= thr[r["product"]]
        judged += ok
        aligned += r["framing"] is not None and (needs(r["framing"], tol) or r["plain"]["product"] is None)
        if r["label"] == "anomaly":
            an += 1
            tp += flag
        else:
            no += 1
            fp += flag
    rec, far = tp / max(an, 1), fp / max(no, 1)
    return {"n": len(rows), "judged": judged, "straightened": aligned, "recall": round(rec, 4),
            "false_alarm_rate": round(far, 4), "J": round(rec - far, 4)}


def tol_json(tol) -> dict:
    return {"max_rot_deg": None if math.isinf(tol[0]) else tol[0], "max_scale": None if math.isinf(tol[1]) else tol[1],
            "max_shift": None if math.isinf(tol[2]) else tol[2]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="debug: images per product and label")
    a = ap.parse_args()
    an = PcbaAnomalyAnalyzer()
    if not an.available:
        sys.exit("PCBA models absent")
    lib = library()
    thr = {p: float(json.loads((ROOT / f"models/pcba/{p}/model.json").read_text(encoding="utf-8"))["threshold"]) for p in PRODUCTS}

    def work_a(im):
        align, f = framing(lib, im)
        return {"framing": f, "plain": short(an(im)),
                "straightened": short(an(im, align=align, force_align=True)) if align else None}

    def work_b(im):
        return {"framing": framing(lib, im)[1]}

    rows_a = walk("A", a.limit, HALF["A"][0] / "progress_alignment_tolerance.jsonl", work_a)
    fr_b = walk("B", a.limit, HALF["B"][0] / "progress_alignment_tolerance.jsonl", work_b)
    saved = {(r["file"], r["variant"]): r for r in
             json.loads((ROOT / "reports/platform/pcba/alignment_halfB.json").read_text(encoding="utf-8"))["rows"]}
    rows_b, agree = [], 0
    for r in fr_b:
        s = saved[(r["file"], r["variant"])]
        w, p = s["without_alignment"], s["with_alignment"]
        rows_b.append({**r, "plain": short(w), "straightened": short(p) if p["aligned"] else None,
                       "deployed_aligned": p["aligned"]})
        exp = r["framing"] is not None and (needs(r["framing"], DEPLOYED) or w["product"] is None)
        agree += exp == p["aligned"]
    # replaying half B needs the straightened score of every photo the new rule straightens
    def replayable(r, tol):
        return not (r["framing"] is not None and (needs(r["framing"], tol) or r["plain"]["product"] is None)
                    and r["straightened"] is None)

    res = {"note": "Tolérance de redressement par produit, choisie sur la moitié A de VisA (recall - fausses alarmes, "
                   "variantes station + recadrée), vérifiée sur la moitié B. Seuils et modèles déployés inchangés.",
           "deployed_tolerance": tol_json(DEPLOYED), "grid": [tol_json(t) for t in GRID],
           "half_B_replay_agreement": {"same_straightening_decision_as_plat26": agree, "n": len(fr_b)},
           "per_product": {}}
    for p in PRODUCTS:
        ra = [r for r in rows_a if r["product"] == p]
        rb = [r for r in rows_b if r["product"] == p]
        scored = [(metrics(ra, t, thr)["J"], -GRID.index(t), t) for t in GRID]
        best = max(scored)[2]
        out = {"chosen_tolerance": tol_json(best)}
        for name, tol in (("deployed", DEPLOYED), ("chosen", best)):
            out[name] = {"half_A": {v: metrics([r for r in ra if r["variant"] == v], tol, thr) for v in ("station", "recadrée")},
                         "half_B": {v: metrics([r for r in rb if r["variant"] == v], tol, thr) for v in ("station", "recadrée")},
                         "half_B_replayable": all(replayable(r, tol) for r in rb)}
        out["grid_half_A_J"] = [{**tol_json(t), "J": j} for j, _, t in sorted(scored, key=lambda x: -x[0])[:8]]
        res["per_product"][p] = out
    if not a.limit:
        res["rows_A"], res["rows_B"] = rows_a, rows_b
        (ROOT / "reports/platform/pcba/alignment_tolerance.json").write_text(
            json.dumps(res, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k not in ("rows_A", "rows_B", "grid")}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
