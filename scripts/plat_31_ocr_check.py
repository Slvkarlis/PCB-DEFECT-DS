"""EXPERIMENTAL OCR of IC markings: check on SYNTHETIC chips (no free dataset of real chip markings).

Each synthetic chip: a dark package (QFP/SOIC-like, with pins), 1-3 lines of a real-looking marking
(part number, date code, lot) in a light grey Hershey font, then rotation (0/90/180/270 + ±3°),
blur, low contrast, noise and a specular highlight. Reading = src/pcbdet/service/ocr.py on the crop.
Metrics: exact line rate and character accuracy (1 - edit distance / length), per difficulty.

Run: ./.venv/Scripts/python.exe -I scripts/plat_31_ocr_check.py [--n 60]
"""
from __future__ import annotations

import argparse
import json

import cv2
import numpy as np

from pcbdet.common.paths import ROOT
from pcbdet.service.ocr import MarkingReader

OUT = ROOT / "reports/platform/ocr"
PARTS = ["LM358", "NE555", "ATMEGA328P", "STM32F103", "TL072", "LM7805", "AMS1117", "CH340G", "MAX232", "ESP32",
         "74HC595", "ULN2003", "LM317", "TPS5430", "MCP2515", "SN75176", "AT24C02", "W25Q32", "PIC16F877", "NRF24L01"]


def lev(a: str, b: str) -> int:
    d = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, cb in enumerate(b, 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (ca != cb))
    return d[-1]


def chip(rng, hard: bool):
    lines = [str(rng.choice(PARTS)), f"{int(rng.integers(10, 26))}{int(rng.integers(1, 53)):02d}", "".join(rng.choice(list("ABCDEFGHJKLMNPRSTUVWXYZ0123456789"), 5))]
    lines = lines[: int(rng.integers(1, 4))]
    W, H = 360, 90 + 55 * len(lines)
    img = np.full((H + 60, W + 60, 3), (60, 110, 40), np.uint8)                 # green board
    for k in range(8):                                                            # pins
        x = 50 + k * (W - 40) // 8
        cv2.rectangle(img, (x, 5), (x + 14, 35), (180, 180, 185), -1)
        cv2.rectangle(img, (x, H + 25), (x + 14, H + 55), (180, 180, 185), -1)
    body = (35 + int(rng.integers(0, 15)),) * 3
    cv2.rectangle(img, (30, 30), (W + 30, H + 30), body, -1)
    ink = int(rng.integers(120, 170) if hard else rng.integers(180, 230))
    for i, t in enumerate(lines):
        cv2.putText(img, t, (55, 95 + 55 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.3 if len(t) < 10 else 1.0, (ink,) * 3, 3, cv2.LINE_AA)
    cv2.circle(img, (60, H + 10), 8, (ink - 40,) * 3, -1)                         # pin-1 dot
    if hard:                                                                      # specular highlight + blur + noise
        yy, xx = np.mgrid[0:img.shape[0], 0:img.shape[1]]
        cx, cy = rng.uniform(0, img.shape[1]), rng.uniform(0, img.shape[0])
        hl = 70 * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * 60 ** 2))
        img = np.clip(img + hl[..., None], 0, 255).astype(np.uint8)
    rot = int(rng.integers(4))
    if rot:
        img = cv2.rotate(img, [cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180, cv2.ROTATE_90_COUNTERCLOCKWISE][rot - 1])
    M = cv2.getRotationMatrix2D((img.shape[1] / 2, img.shape[0] / 2), float(rng.uniform(-3, 3)), 1.0)
    img = cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), borderMode=cv2.BORDER_REPLICATE)
    scale = rng.uniform(0.25, 0.45) if hard else rng.uniform(0.5, 0.8)            # resolution of the photo
    img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    img = cv2.GaussianBlur(img, (0, 0), 1.2 if hard else 0.6)
    img = np.clip(img + rng.normal(0, 7 if hard else 3, img.shape), 0, 255).astype(np.uint8)
    return img, lines, rot * 90


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rd = MarkingReader()
    rng = np.random.default_rng(0)
    rows = []
    for k in range(a.n):
        hard = k % 2 == 1
        img, truth, rot = chip(rng, hard)
        got = [l["text"] for l in rd.read_crop(img)]
        # each true line matched to the closest read line
        accs, exact = [], 0
        for t in truth:
            best = min([lev(t, g) for g in got] or [len(t)])
            accs.append(max(0.0, 1 - best / len(t)))
            exact += best == 0
        rows.append({"hard": hard, "rotation": rot, "truth": truth, "read": got, "char_acc": round(float(np.mean(accs)), 3),
                     "exact_lines": exact, "n_lines": len(truth), "px_height": img.shape[0]})
        if k < 6:
            cv2.imwrite(str(OUT / f"synthetic_chip_{k}.png"), img)
    res = {"n_chips": a.n, "note": "puces SYNTHÉTIQUES : aucun jeu libre de marquages réels de circuits intégrés"}
    for name, sel in (("simple", [r for r in rows if not r["hard"]]), ("difficile", [r for r in rows if r["hard"]])):
        res[name] = {"char_accuracy": round(float(np.mean([r["char_acc"] for r in sel])), 3),
                     "exact_line_rate": round(sum(r["exact_lines"] for r in sel) / sum(r["n_lines"] for r in sel), 3),
                     "rotated_char_accuracy": round(float(np.mean([r["char_acc"] for r in sel if r["rotation"]] or [0])), 3),
                     "upright_char_accuracy": round(float(np.mean([r["char_acc"] for r in sel if not r["rotation"]] or [0])), 3)}
    res["difficile_def"] = "encre grise peu contrastée, reflet, flou σ 1,2, bruit σ 7, boîtier de 25-45 % de la taille (≈ 40-90 px de haut)"
    res["examples"] = rows[:12]
    (OUT / "synthetic_eval.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "examples"}, indent=1))
    for r in rows[:8]:
        print(r["truth"], "->", r["read"], r["char_acc"])


if __name__ == "__main__":
    main()
