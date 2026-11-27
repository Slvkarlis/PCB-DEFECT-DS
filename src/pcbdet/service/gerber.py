"""EXPERIMENTAL — compare a photo of a BARE board with its Gerber copper layer (the design).

Why: the defect detector only knows the defect types it was trained on. The design file says where copper
MUST be and where it must NOT be, so any difference is suspicious, whatever its shape.

Pipeline
  1. Gerber RS-274X parser + rasteriser (this file, no external library): apertures C / R / O / P, linear and
     circular interpolation (G01/G02/G03, G75), flashes (D03), regions (G36/G37), dark/clear polarity (LPD/LPC),
     units MM/IN, format FSLA. Aperture macros (AM) and step-and-repeat are NOT supported (reported).
  2. Copper segmentation of the photo: Otsu threshold on the channel that best separates copper from
     substrate (polarity chosen automatically: the one that best matches the design after alignment).
  3. Registration photo -> design: ECC (enhanced correlation coefficient, Evangelidis 2008) with a homography,
     coarse-to-fine, on blurred masks. Assumes the photo shows the whole board, roughly cropped and upright
     (rotation of a few degrees and perspective are corrected; 90° rotations are tried).
  4. Difference with a tolerance band (registration / etching tolerance): copper missing (design yes, photo no:
     open, mouse bite, pin hole) and copper in excess (design no, photo yes: short, spur, spurious copper).

Status: validated ONLY on synthetic boards (scripts/plat_30_gerber_synthetic.py); no public dataset gives the
Gerber files AND photos of the same real boards. See docs/PLATEFORME.md (D-P22).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import cv2
import numpy as np


# ------------------------------------------------------------------------------------------------ parser
@dataclass
class GerberImage:
    mask: np.ndarray                 # uint8 0/255, row 0 = TOP of the board
    px_per_mm: float
    origin_mm: tuple[float, float]   # board coordinates (x, y) of pixel (0, bottom)
    size_mm: tuple[float, float]
    warnings: list[str] = field(default_factory=list)
    n_objects: int = 0


_NUM = r"[+-]?\d+(?:\.\d*)?"


class _Parser:
    def __init__(self, text: str):
        self.text = text
        self.unit = 1.0               # mm per file unit
        self.dec = (4, 6)
        self.apertures: dict[int, tuple[str, list[float]]] = {}
        self.warnings: list[str] = []
        self.ops: list[tuple] = []    # ("flash", ap, x, y, dark) | ("draw", ap, pts, dark) | ("region", pts, dark)

    def coord(self, s: str | None, axis: int) -> float | None:
        if s is None:
            return None
        if "." in s:
            return float(s) * self.unit
        return int(s) / 10 ** self.dec[axis] * self.unit

    def parse(self) -> "_Parser":
        txt = re.sub(r"\s+", "", self.text)
        # extended commands %...% and word commands ...*
        tokens = re.findall(r"%[^%]*%|[^*%]*\*", txt)
        x = y = 0.0
        ap = None
        interp = "G01"
        dark = True
        region: list | None = None
        cur_path: list | None = None
        for tok in tokens:
            if tok.startswith("%"):
                for cmd in [c for c in tok.strip("%").split("*") if c]:
                    self._extended(cmd)
                    if cmd.startswith("LP"):
                        if cur_path:
                            self.ops.append(("draw", ap, cur_path, dark))
                        cur_path = None
                        dark = cmd[2] == "D"
                continue
            w = tok.rstrip("*")
            if not w or w.startswith("G04"):
                continue
            for g in re.findall(r"G0?([1-3]|36|37|74|75|70|71|90|91)(?!\d)", w):
                g = int(g)
                if g in (1, 2, 3):
                    interp = f"G0{g}"
                elif g == 36:
                    region, cur_path = [], None
                elif g == 37:
                    if region and len(region) >= 3:
                        self.ops.append(("region", region, dark))
                    region = None
                elif g == 70:
                    self.unit = 25.4
                elif g == 71:
                    self.unit = 1.0
            if w.startswith("M02") or w.startswith("M00"):
                break
            m = re.search(r"D(\d+)$", w)
            d = int(m.group(1)) if m else None
            if d is not None and d >= 10 and not re.search(r"[XYIJ]", w):
                if cur_path:
                    self.ops.append(("draw", ap, cur_path, dark))
                cur_path = None
                ap = d
                continue
            xs = re.search(r"X(" + _NUM + ")", w)
            ys = re.search(r"Y(" + _NUM + ")", w)
            ii = re.search(r"I(" + _NUM + ")", w)
            jj = re.search(r"J(" + _NUM + ")", w)
            if not (xs or ys or d in (1, 2, 3)):
                continue
            nx = self.coord(xs.group(1), 0) if xs else x
            ny = self.coord(ys.group(1), 1) if ys else y
            if d is None:
                d = 1  # modal D01 (deprecated but common)
            if d == 2:
                if cur_path:
                    self.ops.append(("draw", ap, cur_path, dark))
                cur_path = None
                if region is not None and len(region) >= 3:
                    self.ops.append(("region", region, dark))
                    region = []
                elif region is not None:
                    region = []
                if region is not None:
                    region.append((nx, ny))
            elif d == 1:
                if interp == "G01":
                    seg = [(nx, ny)]
                else:
                    ci = self.coord(ii.group(1), 0) if ii else 0.0
                    cj = self.coord(jj.group(1), 1) if jj else 0.0
                    seg = self._arc(x, y, nx, ny, ci, cj, interp == "G02")
                if region is not None:
                    if not region:
                        region.append((x, y))
                    region.extend(seg)
                else:
                    if cur_path is None:
                        cur_path = [(x, y)]
                    cur_path.extend(seg)
            elif d == 3:
                if cur_path:
                    self.ops.append(("draw", ap, cur_path, dark))
                cur_path = None
                self.ops.append(("flash", ap, nx, ny, dark))
            x, y = nx, ny
        if cur_path:
            self.ops.append(("draw", ap, cur_path, dark))
        return self

    @staticmethod
    def _arc(x0, y0, x1, y1, i, j, cw) -> list[tuple[float, float]]:
        cx, cy = x0 + i, y0 + j
        r = math.hypot(x0 - cx, y0 - cy)
        a0, a1 = math.atan2(y0 - cy, x0 - cx), math.atan2(y1 - cy, x1 - cx)
        if cw:
            if a1 >= a0 - 1e-9:
                a1 -= 2 * math.pi
        elif a1 <= a0 + 1e-9:
            a1 += 2 * math.pi
        n = max(4, int(abs(a1 - a0) * max(r, 0.1) / 0.05))   # ~50 µm segments
        return [(cx + r * math.cos(a0 + (a1 - a0) * k / n), cy + r * math.sin(a0 + (a1 - a0) * k / n)) for k in range(1, n + 1)]

    def _extended(self, cmd: str) -> None:
        if cmd.startswith("FS"):
            m = re.search(r"X(\d)(\d)Y(\d)(\d)", cmd)
            if m:
                self.dec = (int(m.group(2)), int(m.group(4)))
        elif cmd.startswith("MO"):
            self.unit = 25.4 if "IN" in cmd else 1.0
        elif cmd.startswith("AD"):
            m = re.match(r"ADD(\d+)([A-Za-z_][\w.$]*)(?:,(.*))?", cmd)
            if m:
                params = [float(v) for v in (m.group(3) or "").split("X") if v]
                self.apertures[int(m.group(1))] = (m.group(2), [p * self.unit for p in params])
        elif cmd.startswith("AM"):
            self.warnings.append("macro d'ouverture (AM) non prise en charge : remplacée par un disque")
        elif cmd.startswith("SR") and cmd not in ("SR",) and "X1Y1" not in cmd:
            self.warnings.append("step-and-repeat (SR) non pris en charge")


def render_gerber(text: str, px_per_mm: float = 20.0, margin_mm: float = 1.0) -> GerberImage:
    p = _Parser(text).parse()
    if not p.ops:
        raise ValueError("fichier Gerber vide ou illisible (aucun objet trouvé)")
    pts = []
    for op in p.ops:
        if op[0] == "flash":
            pts.append((op[2], op[3]))
        elif op[0] == "draw":
            pts += op[2]
        else:
            pts += op[1]
    pts = np.array(pts)
    pad = margin_mm + max([max(v[1]) if v[1] else 0 for v in p.apertures.values()] + [0])
    x0, y0 = pts.min(0) - pad
    x1, y1 = pts.max(0) + pad
    W, H = int(math.ceil((x1 - x0) * px_per_mm)), int(math.ceil((y1 - y0) * px_per_mm))
    if W * H > 60e6:
        raise ValueError(f"carte trop grande pour {px_per_mm} px/mm ({W}x{H} px)")
    mask = np.zeros((H, W), np.uint8)
    S = 16  # sub-pixel precision for cv2 drawing (shift=4)

    def P(x, y):
        return int(round((x - x0) * px_per_mm * S)), int(round((y1 - y) * px_per_mm * S))

    for op in p.ops:
        col = 255 if op[-1] else 0
        if op[0] == "region":
            poly = np.array([P(x, y) for x, y in op[1]], np.int32)
            cv2.fillPoly(mask, [poly], col, cv2.LINE_8, shift=4)
            continue
        kind, params = p.apertures.get(op[1], ("C", [0.1]))
        if kind not in ("C", "R", "O", "P"):
            kind, params = "C", [params[0] if params else 0.1]
        if op[0] == "flash":
            cx, cy = P(op[2], op[3])
            if kind in ("C", "P"):
                cv2.circle(mask, (cx, cy), int(params[0] / 2 * px_per_mm * S), col, -1, cv2.LINE_8, shift=4)
            else:
                w, h = params[0] / 2 * px_per_mm * S, params[1] / 2 * px_per_mm * S
                if kind == "R":
                    cv2.rectangle(mask, (int(cx - w), int(cy - h)), (int(cx + w), int(cy + h)), col, -1, cv2.LINE_8, shift=4)
                else:  # obround: rectangle + 2 half discs
                    r = min(w, h)
                    a, b = (w - r, 0) if w > h else (0, h - r)
                    cv2.line(mask, (int(cx - a), int(cy - b)), (int(cx + a), int(cy + b)), col,
                             max(1, int(round(2 * r / S))), cv2.LINE_8, shift=4)
        else:
            width = params[0] if kind in ("C", "P") else min(params[0], params[1])
            th = max(1, int(round(width * px_per_mm)))
            path = np.array([P(x, y) for x, y in op[2]], np.int32)
            cv2.polylines(mask, [path], False, col, th, cv2.LINE_8, shift=4)
            if th > 2:  # round caps / joints
                for q in path:
                    cv2.circle(mask, (int(q[0]), int(q[1])), int(th / 2 * S), col, -1, cv2.LINE_8, shift=4)
    return GerberImage(mask, px_per_mm, (float(x0), float(y0)), (float(x1 - x0), float(y1 - y0)), sorted(set(p.warnings)), len(p.ops))


# ------------------------------------------------------------------------------------------------ comparison
def _otsu(v: np.ndarray) -> float:
    t, _ = cv2.threshold(v.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return float(t)


def copper_masks(img: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """Candidate copper masks. A photo has 3 populations (background, substrate, copper), so a single Otsu
    threshold may split background vs board: Otsu is applied again inside each side (two levels), on three
    channels, in both polarities. The candidate that aligns best with the design is kept."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    out = []
    for name, ch in (("gris", cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)), ("b*", lab[:, :, 2]), ("saturation", hsv[:, :, 1])):
        ch = cv2.GaussianBlur(ch, (0, 0), 1.0)
        t1 = _otsu(ch)
        hi, lo = ch[ch > t1], ch[ch <= t1]
        cands = [(" clair", ch > t1), (" sombre", ch <= t1)]
        if hi.size > 100 and hi.min() < hi.max():
            cands.append((" très clair", ch > _otsu(hi)))
        if lo.size > 100 and lo.min() < lo.max():
            cands.append((" très sombre", ch <= _otsu(lo)))
        out += [(name + k, m.astype(np.uint8) * 255) for k, m in cands]
    return out


def _ecc(src: np.ndarray, dst: np.ndarray, init: np.ndarray, scales=(0.125, 0.25, 0.5)) -> tuple[float, np.ndarray]:
    """Align src (moving) onto dst, coarse to fine. Returns (correlation, 3x3 homography src->dst)."""
    H = init.astype(np.float32)
    cc = -1.0
    for scale in scales:
        s = np.diag([scale, scale, 1]).astype(np.float32)
        a = cv2.resize(src, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        b = cv2.resize(dst, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        a, b = cv2.GaussianBlur(a, (0, 0), 2), cv2.GaussianBlur(b, (0, 0), 2)
        Hs = s @ H @ np.linalg.inv(s)
        try:
            # findTransformECC estimates the warp that maps TEMPLATE coords to INPUT coords: template=b (design), input=a
            cc, Wi = cv2.findTransformECC(b, a, np.linalg.inv(Hs).astype(np.float32), cv2.MOTION_HOMOGRAPHY,
                                          (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-5), None, 5)
            Hs = np.linalg.inv(Wi)
        except cv2.error:
            return -1.0, H
        H = (np.linalg.inv(s) @ Hs @ s).astype(np.float32)
    return float(cc), H


def compare(img: np.ndarray, gerber_text: str, px_per_mm: float = 20.0, tol_mm: float = 0.10, min_area_mm2: float = 0.02) -> dict:
    g = render_gerber(gerber_text, px_per_mm)
    D = g.mask
    h, w = D.shape
    gy, gx = np.nonzero(D[::4, ::4])
    dx0, dx1 = np.percentile(gx * 4, [0.2, 99.8])
    dy0, dy1 = np.percentile(gy * 4, [0.2, 99.8])
    best = None
    for rot in (None, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180, cv2.ROTATE_90_COUNTERCLOCKWISE):
        im = img if rot is None else cv2.rotate(img, rot)
        for name, m in copper_masks(im):
            if (m > 0).mean() > 0.6:      # this polarity calls most of the photo "copper": substrate, not copper
                continue
            # first guess: bounding box of the photo copper -> bounding box of the design copper (robust percentiles)
            ys, xs = np.nonzero(m[::4, ::4])
            if len(xs) < 50:
                continue
            px0, px1 = np.percentile(xs * 4, [0.2, 99.8])
            py0, py1 = np.percentile(ys * 4, [0.2, 99.8])
            sx, sy = (dx1 - dx0) / max(px1 - px0, 1), (dy1 - dy0) / max(py1 - py0, 1)
            init = np.array([[sx, 0, dx0 - sx * px0], [0, sy, dy0 - sy * py0], [0, 0, 1]], np.float32)
            cc, Hm = _ecc(m, D, init, scales=(0.125,))          # coarse screening of every candidate
            if best is None or cc > best[0]:
                best = (cc, Hm, name, rot, m)
    if best is None:
        raise ValueError("aucun cuivre trouvé sur la photo")
    cc, Hm, name, rot, m = best
    cc2, H2 = _ecc(m, D, Hm, scales=(0.25, 0.5))             # refinement of the best one (kept only if it converged)
    if cc2 >= 0:
        cc, Hm = cc2, H2
    photo_cu = cv2.warpPerspective(m, Hm, (w, h), flags=cv2.INTER_NEAREST)
    valid = cv2.warpPerspective(np.full(m.shape, 255, np.uint8), Hm, (w, h), flags=cv2.INTER_NEAREST) > 0
    k = max(1, int(round(tol_mm * px_per_mm)))
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
    d_in, d_out = cv2.erode(D, ker) > 0, cv2.dilate(D, ker) > 0
    p = photo_cu > 0
    missing = (d_in & ~p & valid).astype(np.uint8)      # copper expected, not seen
    extra = (p & ~d_out & valid).astype(np.uint8)       # copper seen where none is expected
    o = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    findings = []
    Hinv = np.linalg.inv(Hm)
    min_px = min_area_mm2 * px_per_mm ** 2
    for kind, mk, label in (("missing", missing, "cuivre manquant (coupure / morsure possible)"),
                            ("extra", extra, "cuivre en trop (court-circuit / éperon possible)")):
        mk = cv2.morphologyEx(mk, cv2.MORPH_OPEN, o)
        n, lab, st, cen = cv2.connectedComponentsWithStats(mk, 8)
        for i in range(1, n):
            x, y, bw, bh, area = st[i]
            if area < min_px:
                continue
            corners = np.array([[[x, y]], [[x + bw, y]], [[x + bw, y + bh]], [[x, y + bh]]], np.float32)
            pc = cv2.perspectiveTransform(corners, Hinv)[:, 0]
            if rot is not None:  # back to the original photo orientation
                pc = _unrotate(pc, rot, img.shape)
            findings.append({"kind": kind, "label": label, "area_mm2": round(area / px_per_mm ** 2, 3),
                             "design_xy_mm": [round(float(g.origin_mm[0] + (x + bw / 2) / px_per_mm), 2), round(float(g.origin_mm[1] + (h - y - bh / 2) / px_per_mm), 2)],
                             "box": [round(float(pc[:, 0].min()), 1), round(float(pc[:, 1].min()), 1), round(float(pc[:, 0].max()), 1), round(float(pc[:, 1].max()), 1)]})
    findings.sort(key=lambda f: -f["area_mm2"])
    for i, f in enumerate(findings):
        f["id"] = i + 1
    ok_align = cc >= 0.6
    agree = float(((p == (D > 0)) & valid).sum() / max(valid.sum(), 1))
    return {"status": "ok" if ok_align else "alignement douteux", "experimental": True,
            "alignment": {"ecc": round(cc, 3), "copper_channel": name, "rotation": {None: 0, cv2.ROTATE_90_CLOCKWISE: 90, cv2.ROTATE_180: 180,
                                                                                  cv2.ROTATE_90_COUNTERCLOCKWISE: 270}[rot],
                          "pixel_agreement": round(agree, 4)},
            "design": {"size_mm": [round(v, 2) for v in g.size_mm], "objects": g.n_objects, "px_per_mm": px_per_mm, "warnings": g.warnings},
            "tolerance_mm": tol_mm, "findings": findings[:50], "n_findings": len(findings),
            "summary": {"missing": sum(f["kind"] == "missing" for f in findings), "extra": sum(f["kind"] == "extra" for f in findings)},
            "_debug": {"photo_cu": photo_cu, "design": D, "missing": missing, "extra": extra}}


def _unrotate(pts: np.ndarray, rot, shape) -> np.ndarray:
    H, W = shape[:2]
    x, y = pts[:, 0], pts[:, 1]
    if rot == cv2.ROTATE_90_CLOCKWISE:        # rotated image (W'=H, H'=W): x' = H-1-y, y' = x
        return np.stack([y, H - 1 - x], 1)
    if rot == cv2.ROTATE_180:
        return np.stack([W - 1 - x, H - 1 - y], 1)
    return np.stack([W - 1 - y, x], 1)        # 90° counter-clockwise: x' = y, y' = W-1-x
