"""Learned orientations per product: chosen on VisA half A, checked on half B (D-P25 follow-up, CPU only).

Finding (scripts/plat_28_pcba_alignment_tolerance.py): the identification is right, but VisA photographed pcb1
in TWO orientations (connector up like the reference: 38 / 102 half-A station photos; connector down, turned
180°: 64 / 102). The deployed straightening turned every connector-down photo upside down to match the
reference, which puts its lighting and shadows where no training photo had them: false alarms of pcb1 station
photos 6 % -> 34 % on half B. The PatchCore bank already learned both orientations.

Result (01/12, docs/PLATEFORME.md § 9.8): NOT kept. Half B, pcb1 station photos: recall 92 % -> 69 %, false alarms
34 % -> 8 %; reframed photos: 90 % / 40 % -> 88 % / 40 % (straightening into the learned orientation does not lower
the false alarms of reframed photos). --write was not used; no model.json has "orientations", so the analyzer
behaves exactly as before.

Fix tried (src/pcbdet/service/pcba.py): model.json "orientations"; rotation measured from the nearest learned
orientation, straightening into that orientation. Nothing is retrained, thresholds unchanged.

Protocol (declared before looking at half B):
- learned orientations of a product = the multiples of 180° (0 or 180) that hold at least 10 % of its half-A
  station photos, using the identification rotation stored by plat_28 (reports/platform/pcba/alignment_tolerance.json);
- the products whose orientations stay [0] behave exactly as deployed, so only their numbers are not rescored;
- for the others, every half-A and half-B photo (station + same random reframing as plat_26 / plat_27) is analysed
  with the new rule and compared with the deployed rule (half A: plat_28 rows; half B: plat_26 rows);
- kept only if, on half B, recall - false-alarm rate is not worse on either variant.

Run: ./.venv/Scripts/python.exe -I scripts/plat_29_pcba_orientations.py [--limit N] [--write]
(≈ 20 min on the 2-core CPU, resumable). --write stores "orientations" in models/pcba/<product>/model.json.
Output: reports/platform/pcba/orientations.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from pcbdet.common.paths import ROOT
from pcbdet.service.pcba import PcbaAnomalyAnalyzer


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


plat26 = _load("plat26", "plat_26_pcba_alignment_halfB.py")
plat28 = _load("plat28", "plat_28_pcba_alignment_tolerance.py")
PRODUCTS = plat26.PRODUCTS
MIN_SHARE = 0.10


def learned_orientations(rows_a: list[dict]) -> dict[str, list[float]]:
    out = {}
    for p in PRODUCTS:
        rots = [r["framing"]["rotation_deg"] for r in rows_a if r["product"] == p and r["variant"] == "station" and r["framing"]]
        modes = np.round(np.asarray(rots) / 180.0).astype(int) % 2 * 180
        out[p] = [float(o) for o in (0, 180) if np.mean(modes == o) >= MIN_SHARE or o == 0]
    return out


def score(rows: list[dict], thr: dict, pick) -> dict:
    res = {}
    for v in ("station", "recadrée"):
        sel = [r for r in rows if r["variant"] == v]
        an = [r for r in sel if r["label"] == "anomaly"]
        no = [r for r in sel if r["label"] == "normal"]

        def flag(r):
            d = pick(r)
            return d is not None and d["status"] == "ok" and d["product"] == r["product"] and d["score"] >= thr[r["product"]]
        rec, far = sum(map(flag, an)) / max(len(an), 1), sum(map(flag, no)) / max(len(no), 1)
        res[v] = {"n": len(sel), "judged": sum(1 for r in sel if (pick(r) or {}).get("product") == r["product"]),
                  "recall": round(rec, 4), "false_alarm_rate": round(far, 4), "J": round(rec - far, 4)}
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="debug: images per product and label")
    ap.add_argument("--write", action="store_true", help="store the orientations in models/pcba/<product>/model.json")
    a = ap.parse_args()
    tol = json.loads((ROOT / "reports/platform/pcba/alignment_tolerance.json").read_text(encoding="utf-8"))
    orient = learned_orientations(tol["rows_A"])
    changed = [p for p in PRODUCTS if orient[p] != [0.0]]
    print("orientations apprises (moitié A) :", orient, flush=True)
    an = PcbaAnomalyAnalyzer()
    for p in PRODUCTS:
        an.products[p]["meta"]["orientations"] = orient[p]
    lib = plat28.library()
    thr = {p: float(an.products[p]["meta"]["threshold"]) for p in PRODUCTS}

    def work(im):
        align, f = plat28.framing(lib, im)
        r = an(im, align=align)
        al = r.get("alignment") or {}
        return {"framing": f, "new": {"status": r["status"], "product": r.get("product"), "score": r.get("score"),
                                      "aligned": bool(al.get("applied")), "orientation_deg": al.get("orientation_deg")}}

    res = {"note": "Orientations apprises par produit (moitié A, ≥ 10 % des photos de station), redressement vers "
                   "l'orientation apprise la plus proche ; vérifié sur la moitié B. Seuils et modèles inchangés.",
           "rule": f"orientation 0 ou 180° retenue si ≥ {MIN_SHARE:.0%} des photos de station de la moitié A",
           "orientations": orient, "per_product": {}}
    saved_b = {(r["file"], r["variant"]): r for r in
               json.loads((ROOT / "reports/platform/pcba/alignment_halfB.json").read_text(encoding="utf-8"))["rows"]}
    dep_a = {(r["file"], r["variant"]): plat28.decide(r, plat28.DEPLOYED) for r in tol["rows_A"]}
    for half in ("A", "B"):
        dest = plat28.HALF[half][0]
        progress = dest / "progress_orientations.jsonl"
        items = json.loads((dest / "items.json").read_text())
        rng = np.random.default_rng(plat28.HALF[half][1])
        done = {}
        if not a.limit and progress.exists():
            for line in progress.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    done[(r["file"], r["variant"])] = r
        rows, seen, t0 = [], {}, time.perf_counter()
        for rel, cat, label in items:
            k = (cat, label)
            seen[k] = seen.get(k, 0) + 1
            if a.limit and seen[k] > a.limit:
                continue
            img = cv2.imread(str(dest / cat / label / Path(rel).name))
            tr, _ = plat26.reframe(img, rng)          # every item draws, so the random sequence is unchanged
            if cat not in changed:
                continue
            key = f"{cat}/{label}/{Path(rel).name}"
            for variant, im in (("station", img), ("recadrée", tr)):
                if (key, variant) in done:
                    rows.append(done[(key, variant)])
                    continue
                rows.append({"file": key, "product": cat, "label": label, "variant": variant, **work(im)})
                if not a.limit:
                    with progress.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(rows[-1], ensure_ascii=False, default=float) + "\n")
            if len(rows) % 40 == 0:
                print(f"moitié {half} : {len(rows)} photos, {time.perf_counter() - t0:.0f} s", flush=True)
        for p in changed:
            rp = [r for r in rows if r["product"] == p]
            if half == "A":
                old = lambda r: dep_a[(r["file"], r["variant"])]
                ra = {(r["file"], r["variant"]): r for r in tol["rows_A"]}
                was = lambda r: (lambda s: s["framing"] is not None and (plat28.needs(s["framing"], plat28.DEPLOYED)
                                                                         or s["plain"]["product"] is None))(ra[(r["file"], r["variant"])])
            else:
                old = lambda r: saved_b[(r["file"], r["variant"])]["with_alignment"]
                was = lambda r: old(r)["aligned"]
            res["per_product"].setdefault(p, {})[f"half_{half}"] = {
                "deployed": score(rp, thr, old), "orientations": score(rp, thr, lambda r: r["new"]),
                "straightened": {v: {"deployed": sum(1 for r in rp if r["variant"] == v and was(r)),
                                     "orientations": sum(1 for r in rp if r["variant"] == v and r["new"]["aligned"])}
                                 for v in ("station", "recadrée")}}
            res["per_product"][p][f"rows_{half}"] = rp
    keep = {}
    for p in changed:
        b = res["per_product"][p]["half_B"]
        keep[p] = all(b["orientations"][v]["J"] >= b["deployed"][v]["J"] for v in ("station", "recadrée"))
    res["kept"] = keep
    if not a.limit:
        (ROOT / "reports/platform/pcba/orientations.json").write_text(
            json.dumps(res, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    print(json.dumps({k: ({p: {h: o[h] for h in o if not h.startswith("rows")} for p, o in v.items()} if k == "per_product" else v)
                      for k, v in res.items()}, indent=1, ensure_ascii=False))
    if a.write and not a.limit:
        for p, ok in keep.items():
            if ok:
                f = ROOT / f"models/pcba/{p}/model.json"
                m = json.loads(f.read_text(encoding="utf-8"))
                m["orientations"] = orient[p]
                m["orientations_rule"] = (f"orientations of >= {MIN_SHARE:.0%} of the half-A station photos "
                                          "(scripts/plat_29_pcba_orientations.py)")
                f.write_text(json.dumps(m, indent=1, ensure_ascii=False), encoding="utf-8")
                print("model.json mis à jour :", p, orient[p])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
