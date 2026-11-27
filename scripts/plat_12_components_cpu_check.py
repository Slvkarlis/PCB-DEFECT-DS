"""Check the trained component detector INSIDE the platform (ONNX, CPU, this PC), on the RF100 test split.

What it measures (reports/platform/components_cpu_check.json):
  - CPU latency per image of the platform path (ComponentAnalyzer: stretch resize + ONNX + NMS);
  - counting error per class on test, at the threshold chosen on VALIDATION in Colab (component_detector.json);
    this must agree with the Colab figure: it proves the ONNX + platform pre/post-processing is faithful;
  - an example figure (reports/platform/components_example_test.jpg): predictions vs annotations.
Labels on disk use the 21 original RF100 classes; both sides are mapped to the canonical classes
(Resistor/Capacitor Jumper -> resistor/capacitor, D-P09).
"""
from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from pcbdet.common.paths import PROCESSED, REPORTS, ROOT
from pcbdet.service.components import MODEL, ComponentAnalyzer, canonical

DATA = PROCESSED / "components_rf100"


def names_from_yaml() -> list[str]:
    lines = (DATA / "data.yaml").read_text(encoding="utf-8").split("names:")[1].strip().splitlines()
    return [l.split(":", 1)[1].strip() for l in lines if ":" in l]


def gt(stem: str, split: str, names: list[str]) -> list[tuple[str, list[float]]]:
    p = DATA / "labels" / split / f"{stem}.txt"
    out = []
    for l in p.read_text(encoding="utf-8").splitlines():
        if l.strip():
            c, x, y, w, h = l.split()
            out.append((canonical(names[int(c)]), [float(x), float(y), float(w), float(h)]))
    return out


def main() -> None:
    ca = ComponentAnalyzer(MODEL)
    assert ca.available, f"missing {MODEL} (+ .json)"
    names = names_from_yaml()
    imgs = sorted((DATA / "images/test").glob("*.jpg"))
    G, P, times = Counter(), Counter(), []
    per_img = []
    ca(cv2.imread(str(imgs[0])))                         # warm-up (session creation)
    for p in imgs:
        img = cv2.imread(str(p))
        t0 = time.perf_counter()
        r = ca(img)
        times.append(time.perf_counter() - t0)
        g = Counter(c for c, _ in gt(p.stem, "test", names))
        pr = Counter(r["counts"])
        G.update(g); P.update(pr)
        per_img.append({k: (pr.get(k, 0), g.get(k, 0)) for k in set(g) | set(pr)})
    classes = sorted(G)
    abs_err = {k: sum(abs(d.get(k, (0, 0))[0] - d.get(k, (0, 0))[1]) for d in per_img) for k in classes}
    res = {
        "model": ca.meta.get("source"), "imgsz": ca.imgsz, "conf_from_validation": ca.conf, "test_images": len(imgs),
        "cpu": "this PC (Ryzen 3 3200U, 2 cores), onnxruntime CPU",
        "seconds_per_image_mean": round(float(np.mean(times)), 3), "seconds_per_image_p90": round(float(np.quantile(times, 0.9)), 3),
        "total_rel_count_error": round(sum(abs_err.values()) / sum(G.values()), 4),
        "per_class": {k: {"annotated": G[k], "detected": P.get(k, 0), "rel_abs_error": round(abs_err[k] / G[k], 4)} for k in classes},
        "colab_test_counting": ca.meta.get("metrics", {}).get("test_counting", {}).get("total_rel_error"),
        "note": "RF100 labels are incomplete: part of the 'extra' detections are real unlabelled parts (error is pessimistic)",
    }
    out = REPORTS / "platform/components_cpu_check.json"
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "per_class"}, indent=1))
    for k, v in sorted(res["per_class"].items(), key=lambda kv: -kv[1]["annotated"]):
        print(f"  {k:24s} annotated {v['annotated']:5d}  detected {v['detected']:5d}  rel.err {v['rel_abs_error']:.3f}")

    # example figure: the test image with the most annotated parts; left = annotations, right = predictions
    p = max(imgs, key=lambda q: len(gt(q.stem, "test", names)))
    img = cv2.imread(str(p))
    h, w = img.shape[:2]
    a, b = img.copy(), img.copy()
    for c, (x, y, bw, bh) in gt(p.stem, "test", names):
        cv2.rectangle(a, (int((x - bw / 2) * w), int((y - bh / 2) * h)), (int((x + bw / 2) * w), int((y + bh / 2) * h)), (0, 200, 0), 1)
    for it in ca(img)["items"]:
        x1, y1, x2, y2 = map(int, it["box"])
        cv2.rectangle(b, (x1, y1), (x2, y2), (0, 140, 255), 1)
    fig = np.hstack([a, np.full((h, 8, 3), 255, np.uint8), b])
    fig = cv2.resize(fig, None, fx=1.6, fy=1.6, interpolation=cv2.INTER_NEAREST)
    cv2.putText(fig, "annotations RF100", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 200, 0), 2)
    cv2.putText(fig, "detections (plateforme, CPU)", (int((w + 8) * 1.6) + 10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 140, 255), 2)
    cv2.imwrite(str(REPORTS / "platform/components_example_test.jpg"), fig, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print("figure:", p.name, "->", (REPORTS / "platform/components_example_test.jpg").relative_to(ROOT))


if __name__ == "__main__":
    main()
