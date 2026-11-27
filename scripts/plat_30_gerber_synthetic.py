"""EXPERIMENTAL Gerber <-> photo comparison: evaluation on SYNTHETIC boards (no real Gerber+photo dataset exists).

For each of N random boards:
  1. write a real RS-274X Gerber copper layer (traces, round/rectangular/obround pads, vias, arcs, a copper pour
     with a clear-polarity cut-out) -> parsed back by OUR parser (src/pcbdet/service/gerber.py);
  2. build a "photo": the copper drawn in tin colour on a textured green substrate, with injected defects
     (k opens = copper removed across a trace, k extras = copper bridge / spur), then a random homography
     (rotation ±4°, perspective, scale, offset), a dark background margin, blur, illumination gradient, noise;
  3. compare and match findings to the injected defects in DESIGN coordinates (distance <= 0.8 mm).
Reported: recall per defect kind, false findings per board, alignment quality, time. Synthetic = optimistic:
real photos add reflections, solder mask colour variations, silkscreen, and less precise cropping.

Run: ./.venv/Scripts/python.exe -I scripts/plat_30_gerber_synthetic.py [--n 30]
"""
from __future__ import annotations

import argparse
import json
import time

import cv2
import numpy as np

from pcbdet.common.paths import ROOT
from pcbdet.service.gerber import compare, render_gerber

OUT = ROOT / "reports/platform/gerber"


def make_gerber(rng: np.random.Generator) -> tuple[str, list[tuple[float, float, float, float, float]]]:
    """Returns (gerber text, list of straight trace segments (x0, y0, x1, y1, width) in mm)."""
    W, H = 40.0, 30.0
    lines = ["G04 synthetic board, PCB Intelligence test*", "%FSLAX46Y46*%", "%MOMM*%", "%LPD*%",
             "%ADD10C,0.300000*%", "%ADD11C,0.450000*%", "%ADD12C,1.400000*%", "%ADD13R,1.600000X0.900000*%",
             "%ADD14O,2.000000X1.000000*%", "%ADD15C,0.800000*%", "%ADD16C,0.250000*%"]

    def c(v):
        return f"{int(round(v * 1e6))}"

    segs = []
    # board outline-ish ground ring on the copper layer: a pour region with a cut-out (clear polarity)
    lines += ["G36*", f"X{c(1)}Y{c(1)}D02*", f"X{c(9)}Y{c(1)}D01*", f"X{c(9)}Y{c(9)}D01*", f"X{c(1)}Y{c(9)}D01*", f"X{c(1)}Y{c(1)}D01*", "G37*",
              "%LPC*%", "G36*", f"X{c(4)}Y{c(4)}D02*", f"X{c(6)}Y{c(4)}D01*", f"X{c(6)}Y{c(6)}D01*", f"X{c(4)}Y{c(6)}D01*", f"X{c(4)}Y{c(4)}D01*", "G37*", "%LPD*%"]
    # pads on a grid, then traces (Manhattan) between random pad pairs
    pads = []
    for _ in range(int(rng.integers(14, 22))):
        x, y = float(rng.uniform(12, W - 3)), float(rng.uniform(3, H - 3))
        if all(abs(x - p[0]) > 3 or abs(y - p[1]) > 3 for p in pads):
            pads.append((round(x, 2), round(y, 2)))
    for k in range(0, len(pads) - 1, 2):
        (x0, y0), (x1, y1) = pads[k], pads[k + 1]
        ap, w = (10, 0.30) if rng.random() < 0.6 else (11, 0.45)
        lines += [f"D{ap}*", f"X{c(x0)}Y{c(y0)}D02*", f"X{c(x1)}Y{c(y0)}D01*", f"X{c(x1)}Y{c(y1)}D01*"]
        segs += [(x0, y0, x1, y0, w), (x1, y0, x1, y1, w)]
    # one arc trace (G02/G03 with G75)
    lines += ["D10*", "G75*", f"X{c(14)}Y{c(26)}D02*", "G03*", f"X{c(20)}Y{c(26)}I{c(3)}J{c(0)}D01*", "G01*"]
    for k, (x, y) in enumerate(pads):
        lines += [f"D{(12, 13, 14)[k % 3]}*", f"X{c(x)}Y{c(y)}D03*"]
    lines += ["D15*"] + [f"X{c(float(rng.uniform(12, W - 2)))}Y{c(float(rng.uniform(2, H - 2)))}D03*" for _ in range(6)]
    lines += ["M02*"]
    return "\n".join(lines) + "\n", segs


def make_photo(rng: np.random.Generator, gtxt: str, segs, k_open: int = 3, k_extra: int = 3, hard: bool = False):
    ppm = 25.0
    g = render_gerber(gtxt, ppm, margin_mm=1.0)
    cu = g.mask.copy()
    H, W = cu.shape
    x0, y0 = g.origin_mm
    to_px = lambda x, y: (int(round((x - x0) * ppm)), int(round((y0 + g.size_mm[1] - y) * ppm)))
    defects = []
    long = [s for s in segs if abs(s[2] - s[0]) + abs(s[3] - s[1]) > 4]
    for s in rng.permutation(len(long))[:k_open]:                     # opens: cut across a trace
        xa, ya, xb, yb, w = long[s]
        t = float(rng.uniform(0.3, 0.7))
        x, y = xa + t * (xb - xa), ya + t * (yb - ya)
        L = float(rng.uniform(0.25, 0.5))
        horiz = abs(yb - ya) < 1e-6
        dx, dy = (L / 2, w) if horiz else (w, L / 2)
        p0, p1 = to_px(x - dx, y + dy), to_px(x + dx, y - dy)
        cv2.rectangle(cu, p0, p1, 0, -1)
        defects.append({"kind": "missing", "xy_mm": (x, y), "size": "grand"})
    for s in rng.permutation(len(long))[:2]:                         # small mouse bites: notch on a trace edge
        xa, ya, xb, yb, w = long[s]
        t = float(rng.uniform(0.2, 0.8))
        x, y = xa + t * (xb - xa), ya + t * (yb - ya)
        horiz = abs(yb - ya) < 1e-6
        ex, ey = (x, y + w / 2) if horiz else (x + w / 2, y)
        cv2.circle(cu, to_px(ex, ey), int(round(float(rng.uniform(0.12, 0.18)) * ppm)), 0, -1)
        defects.append({"kind": "missing", "xy_mm": (ex, ey), "size": "petit"})
    for _ in range(k_extra):                                         # extras: copper blob / spur on free substrate
        for _try in range(200):
            x, y = float(rng.uniform(11, g.origin_mm[0] + g.size_mm[0] - 2)), float(rng.uniform(2, g.origin_mm[1] + g.size_mm[1] - 2))
            px, py = to_px(x, y)
            r = int(rng.uniform(0.25, 0.45) * ppm)
            if g.mask[max(0, py - 3 * r):py + 3 * r, max(0, px - 3 * r):px + 3 * r].max() == 0:
                cv2.ellipse(cu, (px, py), (r, int(r * rng.uniform(0.5, 1.0))), float(rng.uniform(0, 180)), 0, 360, 255, -1)
                defects.append({"kind": "extra", "xy_mm": (x, y), "size": "grand"})
                break
    # colours + texture
    sub = np.zeros((H, W, 3), np.float32) + np.array([55, 105, 35], np.float32)
    sub += cv2.GaussianBlur(rng.normal(0, 18, (H, W, 1)).astype(np.float32), (0, 0), 3)[..., None] if False else \
        cv2.GaussianBlur(rng.normal(0, 18, (H, W)).astype(np.float32), (0, 0), 3)[..., None]
    for _ in range(2):                                               # small spurs (0.15-0.2 mm) touching a trace
        xa, ya, xb, yb, w = long[int(rng.integers(len(long)))]
        t = float(rng.uniform(0.2, 0.8))
        x, y = xa + t * (xb - xa), ya + t * (yb - ya)
        horiz = abs(yb - ya) < 1e-6
        L = float(rng.uniform(0.15, 0.2))
        ex, ey = (x, y + w / 2 + L / 2) if horiz else (x + w / 2 + L / 2, y)
        cv2.circle(cu, to_px(ex, ey), int(round(L / 2 * ppm)) + 1, 255, -1)
        defects.append({"kind": "extra", "xy_mm": (ex, ey), "size": "petit"})
    copper = np.array([90, 175, 205], np.float32) + rng.normal(0, 6, 3).astype(np.float32)
    a = cv2.GaussianBlur(cu.astype(np.float32) / 255, (0, 0), 0.8)[..., None]
    img = sub * (1 - a) + copper * a
    if hard:                                                         # white silkscreen text and outlines on the substrate
        img = np.clip(img, 0, 255).astype(np.uint8)
        for _ in range(6):
            org = (int(rng.uniform(0.05, 0.8) * W), int(rng.uniform(0.1, 0.95) * H))
            txt = rng.choice(["R12", "C7", "U3", "J1", "+5V", "GND", "REV B"])
            cv2.putText(img, str(txt), org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (225, 230, 230), 2, cv2.LINE_AA)
        for _ in range(3):
            x, y = int(rng.uniform(0.05, 0.85) * W), int(rng.uniform(0.05, 0.85) * H)
            cv2.rectangle(img, (x, y), (x + 40, y + 25), (225, 230, 230), 2)
        img = img.astype(np.float32)
    # board on a dark table, random homography
    big = np.full((int(H * 1.25), int(W * 1.25), 3), 25, np.float32)
    oy, ox = (big.shape[0] - H) // 2, (big.shape[1] - W) // 2
    big[oy:oy + H, ox:ox + W] = img
    ang = np.deg2rad(rng.uniform(-4, 4))
    sc = rng.uniform(0.85, 1.1)
    cx, cy = big.shape[1] / 2, big.shape[0] / 2
    A = np.array([[sc * np.cos(ang), -sc * np.sin(ang), 0], [sc * np.sin(ang), sc * np.cos(ang), 0], [0, 0, 1]])
    T1 = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]])
    T2 = np.array([[1, 0, cx + rng.uniform(-20, 20)], [0, 1, cy + rng.uniform(-20, 20)], [0, 0, 1]])
    Pp = np.eye(3)
    Pp[2, 0], Pp[2, 1] = rng.uniform(-4e-5, 4e-5), rng.uniform(-4e-5, 4e-5)
    M = T2 @ Pp @ A @ T1
    out = cv2.warpPerspective(big, M, (big.shape[1], big.shape[0]), flags=cv2.INTER_LINEAR, borderValue=(25, 25, 25))
    yy, xx = np.mgrid[0:out.shape[0], 0:out.shape[1]].astype(np.float32)
    grad = 0.8 + 0.35 * (xx / out.shape[1]) * rng.uniform(0.5, 1) + 0.1 * (yy / out.shape[0])
    out = out * grad[..., None]
    out = cv2.GaussianBlur(out, (0, 0), 1.6 if hard else 1.0) + rng.normal(0, 8 if hard else 4, out.shape)
    out = np.clip(out, 0, 255).astype(np.uint8)
    if hard and rng.random() < 0.5:                                  # photo taken in another orientation
        out = cv2.rotate(out, [cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180][int(rng.integers(2))])
    return out, defects


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--tol", type=float, default=0.10)
    ap.add_argument("--min-area", type=float, default=0.02)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    rows, fp, times, eccs = [], 0, [], []
    hits, totals = {}, {}
    for b in range(a.n):
        gtxt, segs = make_gerber(rng)
        hard = b % 2 == 1                     # every other board: silkscreen, more blur/noise, rotated photo
        photo, defects = make_photo(rng, gtxt, segs, hard=hard)
        t0 = time.perf_counter()
        r = compare(photo, gtxt, px_per_mm=20.0, tol_mm=a.tol, min_area_mm2=a.min_area)
        times.append(time.perf_counter() - t0)
        eccs.append(r["alignment"]["ecc"])
        used = set()
        for d in defects:
            key = f"{d['kind']}_{d['size']}_{'difficile' if hard else 'simple'}"
            totals[key] = totals.get(key, 0) + 1
            hits.setdefault(key, 0)
            best = None
            for f in r["findings"]:
                dist = np.hypot(f["design_xy_mm"][0] - d["xy_mm"][0], f["design_xy_mm"][1] - d["xy_mm"][1])
                if f["kind"] == d["kind"] and dist <= 0.8 and f["id"] not in used and (best is None or dist < best[0]):
                    best = (dist, f["id"])
            if best:
                used.add(best[1])
                hits[key] += 1
        n_fp = len([f for f in r["findings"] if f["id"] not in used])
        fp += n_fp
        rows.append({"board": b, "hard": hard, "ecc": r["alignment"]["ecc"], "rotation": r["alignment"]["rotation"], "status": r["status"],
                     "injected": len(defects), "found": len(used), "false_findings": n_fp, "seconds": round(times[-1], 2)})
        if b < 3 and not a.tag:  # illustrations: photo with findings, design, difference
            vis = photo.copy()
            for f in r["findings"]:
                x1, y1, x2, y2 = (int(v) for v in f["box"])
                col = (0, 0, 255) if f["kind"] == "missing" else (255, 0, 255)
                cv2.rectangle(vis, (x1 - 6, y1 - 6), (x2 + 6, y2 + 6), col, 2)
            dbg = r["_debug"]
            diff = cv2.merge([dbg["extra"] * 255, dbg["design"] // 3, dbg["missing"] * 255])
            h = 420
            tiles = [cv2.resize(x, (int(x.shape[1] * h / x.shape[0]), h)) for x in (vis, cv2.cvtColor(dbg["design"], cv2.COLOR_GRAY2BGR), diff)]
            cv2.imwrite(str(OUT / f"synthetic_board_{b}.jpg"), np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 88])
            if b == 0:
                (OUT / "synthetic_board_0.gbr").write_text(gtxt, encoding="utf-8")
                cv2.imwrite(str(OUT / "synthetic_board_0_photo.jpg"), photo, [cv2.IMWRITE_JPEG_QUALITY, 92])
        print(rows[-1], flush=True)
    fp_s = sum(r["false_findings"] for r in rows if not r["hard"]) / max(1, sum(not r["hard"] for r in rows))
    fp_h = sum(r["false_findings"] for r in rows if r["hard"]) / max(1, sum(r["hard"] for r in rows))
    res = {"n_boards": a.n, "tol_mm": a.tol, "min_area_mm2": a.min_area, "recall": {k: round(hits[k] / max(totals[k], 1), 4) for k in sorted(hits)}, "injected": dict(sorted(totals.items())),
           "false_findings_per_board": {"simple": round(fp_s, 3), "difficile": round(fp_h, 3)},
           "defect_sizes_mm": {"grand": "coupure 0,25-0,5 mm ; îlot de cuivre Ø 0,5-0,9 mm", "petit": "morsure r = 0,12-0,18 mm ; éperon 0,15-0,2 mm"},
           "difficile": "sérigraphie blanche (texte, cadres), flou σ 1,6 px, bruit σ 8, photo tournée de 90° ou 180° une fois sur deux", "ecc_median": round(float(np.median(eccs)), 3),
           "ecc_min": round(float(np.min(eccs)), 3), "aligned_ok": int(sum(e >= 0.6 for e in eccs)),
           "seconds_median": round(float(np.median(times)), 2), "boards": rows,
           "note": "planches SYNTHÉTIQUES (optimiste) : aucune donnée réelle Gerber + photo disponible"}
    (OUT / f"synthetic_eval{a.tag}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "boards"}, indent=1))


if __name__ == "__main__":
    main()
