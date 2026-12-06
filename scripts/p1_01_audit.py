"""Step 1 (Part 1): data audit.

- automatic label checks (flags written back into data/interim/records_audit_<source>.jsonl)
- physical scale estimation per source (pad pitch / trace width) + verification images
- class imbalance, defect size statistics in px and mm, groups (boards / layouts)
- near-duplicate analysis with perceptual hashes (leakage risk of the original splits)
- DsPCBSD+ COCO vs YOLO label consistency, PKU XML size consistency

Outputs: results/audit/*.csv|*.png|audit_summary.json   (the French report is written from these)
Run:     ./.venv/Scripts/python.exe -I scripts/p1_01_audit.py
"""
from __future__ import annotations

import collections
import json
import random

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pcbdet.common.io import write_json
from pcbdet.common.paths import INTERIM, REPORTS, ROOT, ensure_dir
from pcbdet.data import audit, leakage, scale
from pcbdet.data.records import load_records, save_records
from pcbdet.viz.sheets import class_sheet, grid

OUT = ensure_dir(REPORTS / "audit")
SOURCES = ["dspcbsd", "pku", "deeppcb", "pcbdefect"]
DSPCBSD_ASSUMED_PX_PER_MM = 60.0     # assumption, see JOURNAL (no optical resolution published)
PCBDEFECT_SCANNER_PX_PER_MM = 1600 / 25.4  # 63.0 px/mm, 1600 dpi flatbed scanner


def load_all() -> dict[str, list]:
    return {s: load_records(INTERIM / f"records_raw_{s}.jsonl") for s in SOURCES}


# --------------------------------------------------------------------------------------- scale
def scale_pku(recs: list) -> dict:
    """px/mm per PKU board from the pad pitch of its defect-free template."""
    out, tiles = {}, []
    for r in [r for r in recs if r.meta.get("template")]:
        img = cv2.imread(str(r.abspath))
        est = scale.pitch_px_per_mm(img, r_min=15, r_max=45)
        out[r.group] = dict(px_per_mm=round(est.px_per_mm, 2), pitch_px=round(est.pitch_px, 1),
                            support=est.support, n_circles=est.n_circles)
        vis = img.copy()
        for x, y, rr in est.circles:
            cv2.circle(vis, (int(x), int(y)), int(rr), (0, 0, 255), 3)
        ppm = est.px_per_mm
        cv2.line(vis, (40, 70), (40 + int(10 * ppm), 70), (0, 255, 255), 10)
        cv2.putText(vis, f"{r.group}: 10 mm = {10 * ppm:.0f}px ({ppm:.1f} px/mm)", (40, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 255, 255), 4)
        f = 600 / max(vis.shape[:2])
        t = cv2.resize(vis, (int(vis.shape[1] * f), int(vis.shape[0] * f)), interpolation=cv2.INTER_AREA)
        canvas = np.zeros((600, 600, 3), np.uint8)
        canvas[:t.shape[0], :t.shape[1]] = t
        tiles.append(canvas)
    cv2.imwrite(str(OUT / "scale_pku_boards.jpg"), grid(tiles, 5, "PKU: pad pitch (2.54 mm) -> px/mm, yellow bar = 10 mm"))
    return out


def scale_pcbdefect(recs: list) -> pd.DataFrame:
    rows = []
    for r in recs:
        img = cv2.imread(str(r.abspath))
        est = scale.pitch_px_per_mm(img)
        tw_mode, tw_med, cu = scale.trace_width_px(img, "red_lab_a")
        rows.append(dict(image_id=r.image_id, group=r.group, width=r.width, height=r.height,
                         pitch_px_per_mm=est.px_per_mm if est.ok else np.nan, pitch_support=est.support,
                         trace_mode_px=tw_mode, trace_median_px=tw_med, copper_frac=cu))
    return pd.DataFrame(rows)


def scale_trace_sample(recs: list, mode: str, n: int, key=lambda r: "all", seed: int = 0) -> pd.DataFrame:
    rng = random.Random(seed)
    by = collections.defaultdict(list)
    for r in recs:
        if not r.meta.get("template"):
            by[key(r)].append(r)
    rows = []
    for k, rs in by.items():
        for r in rng.sample(rs, min(n, len(rs))):
            img = cv2.imread(str(r.abspath))
            m = scale.copper_mask(img, mode)
            w = scale.local_widths(m)
            rows.append(dict(key=k, image_id=r.image_id, trace_mode_px=scale.hist_mode(w),
                             trace_median_px=float(np.median(w)) if len(w) else np.nan, copper_frac=float(m.mean()),
                             widths=w))
    return pd.DataFrame(rows)


def hole_diameters_dspcbsd(recs: list, n: int = 400, seed: int = 0) -> np.ndarray:
    """Diameter of dark drilled holes inside bright copper pads (DsPCBSD+ crops)."""
    rng = random.Random(seed)
    diam = []
    for r in rng.sample(recs, min(n, len(recs))):
        img = cv2.imread(str(r.abspath))
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        c = scale.detect_circles(g, 4, 20, param2=22)
        for x, y, rr in c:
            xi, yi = int(x), int(y)
            if 0 <= yi < g.shape[0] and 0 <= xi < g.shape[1]:
                inner = g[max(0, yi - 2):yi + 3, max(0, xi - 2):xi + 3].mean()
                ring = []
                for ang in np.linspace(0, 2 * np.pi, 16, endpoint=False):
                    px, py = int(x + 1.6 * rr * np.cos(ang)), int(y + 1.6 * rr * np.sin(ang))
                    if 0 <= py < g.shape[0] and 0 <= px < g.shape[1]:
                        ring.append(g[py, px])
                if ring and np.median(ring) > inner + 40:  # dark centre, bright copper ring around
                    diam.append(2 * rr)
    return np.array(diam)


# ----------------------------------------------------------------------------------- leakage
def near_duplicates(recs: list, name: str, max_dist: int = 10) -> dict:
    paths = [str(r.abspath) for r in recs]
    h = leakage.phash_many(paths)
    pairs = leakage.hamming_pairs(h, max_dist)
    dist_hist = collections.Counter(d for _, _, d in pairs)
    res = {"n_images": len(recs), "pairs_by_distance": {int(k): int(v) for k, v in sorted(dist_hist.items())}}
    # cross original-split pairs (only meaningful when the source ships a split)
    if any("orig_split" in r.meta for r in recs):
        cross = collections.Counter()
        for i, j, d in pairs:
            if recs[i].meta.get("orig_split") != recs[j].meta.get("orig_split"):
                cross[d] += 1
        res["cross_orig_split_pairs_by_distance"] = {int(k): int(v) for k, v in sorted(cross.items())}
    # visual sample of pairs per distance bucket
    rng = random.Random(0)
    tiles = []
    for dmax in (0, 2, 4, 6, 8, 10):
        cand = [(i, j, d) for i, j, d in pairs if (d <= dmax and d > dmax - 2) or (dmax == 0 and d == 0)]
        for i, j, d in rng.sample(cand, min(3, len(cand))):
            a = cv2.imread(paths[i])
            b = cv2.imread(paths[j])
            sz = 160
            a = cv2.resize(a, (sz, sz))
            b = cv2.resize(b, (sz, sz))
            pair = np.hstack([a, np.zeros((sz, 4, 3), np.uint8), b])
            cv2.putText(pair, f"d={d}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            tiles.append(pair)
    if tiles:
        cv2.imwrite(str(OUT / f"neardup_{name}.jpg"), grid(tiles, 3, f"{name}: near-duplicate pairs (pHash Hamming distance)"))
    np.save(INTERIM / f"phash_{name}.npy", h)
    return res, pairs


# ------------------------------------------------------------------------------ consistency
def dspcbsd_coco_vs_yolo(recs: list) -> dict:
    """Compare COCO boxes (used by our loader) with the YOLO label files of the release."""
    names = ["SH", "SP", "SC", "OP", "MB", "HB", "CS", "CFO", "BMFO"]
    n_img, n_count_mismatch, n_box_mismatch, n_cls_mismatch = 0, 0, 0, 0
    max_err = 0.0
    for r in recs:
        split = r.meta["orig_split"]
        lab = ROOT / "data/raw/dspcbsd/Data_YOLO/labels" / split / (r.image_id.split("/", 1)[1] + ".txt")
        rows = [l.split() for l in lab.read_text().splitlines() if l.strip()]
        n_img += 1
        if len(rows) != len(r.boxes):
            n_count_mismatch += 1
            continue
        yb = []
        for c, cx, cy, w, h in rows:
            cx, cy, w, h = float(cx) * r.width, float(cy) * r.height, float(w) * r.width, float(h) * r.height
            yb.append((names[int(c)], [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]))
        used = set()
        for b in r.boxes:
            best, bj = 1e9, -1
            for j, (_, xy) in enumerate(yb):
                if j in used:
                    continue
                e = max(abs(np.array(xy) - np.array(b.xyxy)))
                if e < best:
                    best, bj = e, j
            used.add(bj)
            max_err = max(max_err, best)
            if best > 2:
                n_box_mismatch += 1
            elif yb[bj][0] != b.src_cls:
                n_cls_mismatch += 1
    return dict(images=n_img, count_mismatch=n_count_mismatch, box_mismatch_gt2px=n_box_mismatch,
                class_mismatch=n_cls_mismatch, max_abs_coord_err_px=round(max_err, 2), yolo_class_order=names)


# ------------------------------------------------------------------------------------ figures
def fig_class_counts(boxes: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(18, 4))
    for ax, s in zip(axes, SOURCES):
        c = boxes[boxes.source == s].src_cls.value_counts()
        ax.barh(c.index[::-1], c.values[::-1], color="#4C72B0")
        ax.set_title(f"{s} ({c.sum()} boîtes)")
        for i, v in enumerate(c.values[::-1]):
            ax.text(v, i, f" {v}", va="center", fontsize=8)
    fig.suptitle("Nombre de défauts annotés par classe (classes d'origine)")
    fig.tight_layout()
    fig.savefig(OUT / "class_counts.png", dpi=130)
    plt.close(fig)


def fig_sizes(boxes: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.5))
    bins_px = np.logspace(0, 3.2, 50)
    bins_mm = np.logspace(-1.5, 1.2, 50)
    for s in SOURCES:
        d = boxes[boxes.source == s]
        axes[0].hist(d.sqrt_area, bins=bins_px, histtype="step", lw=2, label=s, density=True)
        axes[1].hist(d.size_mm.dropna(), bins=bins_mm, histtype="step", lw=2, label=s, density=True)
    for ax, t in zip(axes, ["taille du défaut en pixels  (√(largeur×hauteur), résolution native)",
                            "taille physique du défaut en mm (selon l'échelle estimée)"]):
        ax.set_xscale("log")
        ax.set_title(t)
        ax.legend()
    axes[0].axvline(8, color="red", ls="--")
    axes[0].text(8, axes[0].get_ylim()[1] * 0.9, " 8 px", color="red")
    fig.tight_layout()
    fig.savefig(OUT / "defect_sizes.png", dpi=130)
    plt.close(fig)


def main() -> None:
    random.seed(0)
    np.random.seed(0)
    recs = load_all()
    summary: dict = {}

    # ---- 1. automatic label checks (flags written in place)
    flags = pd.concat([audit.label_checks(recs[s]) for s in SOURCES], ignore_index=True)
    flags.to_csv(OUT / "label_flags.csv", index=False)
    summary["label_flags"] = flags.groupby(["source", "flag"]).size().unstack(fill_value=0).to_dict(orient="index")
    print("label flags:\n", flags.groupby(["source", "flag"]).size().unstack(fill_value=0))

    # ---- 2. scale
    pku_scale = scale_pku(recs["pku"])
    summary["scale_pku"] = pku_scale
    print("pku scale:", pku_scale)
    for r in recs["pku"]:
        r.px_per_mm = pku_scale[r.group]["px_per_mm"]
    pcbd = scale_pcbdefect(recs["pcbdefect"])
    pcbd.to_csv(OUT / "scale_pcbdefect.csv", index=False)
    summary["scale_pcbdefect"] = {
        "pitch_px_per_mm_median": float(pcbd.pitch_px_per_mm.median()),
        "pitch_valid_images": int(pcbd.pitch_px_per_mm.notna().sum()),
        "trace_mode_px_median": float(pcbd.trace_mode_px.median()),
        "trace_mode_px_p10_p90": [float(pcbd.trace_mode_px.quantile(.1)), float(pcbd.trace_mode_px.quantile(.9))],
        "scanner_px_per_mm": PCBDEFECT_SCANNER_PX_PER_MM,
    }
    for r in recs["pcbdefect"]:
        r.px_per_mm = PCBDEFECT_SCANNER_PX_PER_MM
    ds_tw = scale_trace_sample(recs["dspcbsd"], "bright_gray", 300, key=lambda r: r.meta["prefix"])
    dp_tw = scale_trace_sample(recs["deeppcb"], "dark_gray", 300)
    holes = hole_diameters_dspcbsd(recs["dspcbsd"])
    summary["scale_dspcbsd"] = {
        "assumed_px_per_mm": DSPCBSD_ASSUMED_PX_PER_MM,
        "trace_mode_px_by_prefix": {k: float(scale.hist_mode(np.concatenate(list(g.widths))))
                                    for k, g in ds_tw.groupby("key")},
        "hole_diameter_px_p25_p50_p75": [float(np.percentile(holes, q)) for q in (25, 50, 75)] if len(holes) else None,
        "n_holes": int(len(holes)),
    }
    summary["scale_deeppcb"] = {"stated_px_per_mm": 48.0,
                                "trace_mode_px": float(scale.hist_mode(np.concatenate(list(dp_tw.widths))))}
    for r in recs["dspcbsd"]:
        r.px_per_mm = DSPCBSD_ASSUMED_PX_PER_MM
    print("scale summary:", json.dumps({k: summary[k] for k in summary if k.startswith("scale")}, indent=1, default=str))

    # ---- 3. statistics
    imgs, boxes = zip(*(audit.frames(recs[s]) for s in SOURCES))
    imgs, boxes = pd.concat(imgs, ignore_index=True), pd.concat(boxes, ignore_index=True)
    imgs.to_csv(OUT / "images.csv", index=False)
    boxes.to_csv(OUT / "boxes.csv", index=False)
    ct = audit.class_table(boxes)
    ct.to_csv(OUT / "class_counts.csv")
    st = audit.size_table(boxes, ["source", "src_cls"])
    st.to_csv(OUT / "sizes_by_source_class.csv")
    st_src = audit.size_table(boxes, ["source"])
    st_src.to_csv(OUT / "sizes_by_source.csv")
    print(st_src)
    summary["per_source"] = {}
    for s in SOURCES:
        im = imgs[imgs.source == s]
        bx = boxes[boxes.source == s]
        summary["per_source"][s] = dict(
            images=int(len(im)), templates=int(im.template.sum()), boxes=int(len(bx)),
            boxes_per_defect_image=round(float(bx.groupby("image_id").size().mean()), 2),
            groups=int(im.group.nunique()) if im.group.notna().any() else None,
            image_sizes={f"{w}x{h}": int(n) for (w, h), n in im.groupby(["width", "height"]).size().sort_values(ascending=False).head(5).items()},
            classes=bx.src_cls.value_counts().to_dict(),
            imbalance_ratio=round(audit.imbalance_ratio(bx.src_cls.value_counts()), 2),
        )
    summary["per_source"]["dspcbsd"]["prefixes"] = imgs[imgs.source == "dspcbsd"].prefix.value_counts().to_dict()
    summary["dspcbsd_class_by_prefix"] = boxes[boxes.source == "dspcbsd"].pivot_table(
        index="prefix", columns="src_cls", values="k", aggfunc="count", fill_value=0).to_dict(orient="index")
    fig_class_counts(boxes)
    fig_sizes(boxes)

    # ---- 4. near duplicates / leakage
    summary["near_duplicates"] = {}
    for s in SOURCES:
        rs = [r for r in recs[s] if not r.meta.get("template")]
        res, pairs = near_duplicates(rs, s)
        summary["near_duplicates"][s] = res
        print(s, "near-dup:", res)

    # ---- 5. consistency checks
    summary["dspcbsd_coco_vs_yolo"] = dspcbsd_coco_vs_yolo(recs["dspcbsd"])
    print("coco vs yolo:", summary["dspcbsd_coco_vs_yolo"])
    pku_bad = [r.image_id for r in recs["pku"] if not r.meta.get("template") and tuple(r.meta["xml_size"]) != (r.width, r.height)]
    summary["pku_xml_size_mismatch"] = pku_bad
    print("pku xml size mismatches:", len(pku_bad))

    # ---- 6. per-class contact sheets (visual verification), source classes
    sheet_dir = ensure_dir(OUT / "sheets")
    for s in SOURCES:
        for c in sorted({b.src_cls for r in recs[s] for b in r.boxes}):
            g = class_sheet(recs[s], c, n=32, ncol=8, use_src_cls=True, title=f"{s} / {c}", show_flags=True)
            cv2.imwrite(str(sheet_dir / f"{s}__{c}.jpg"), g)

    # ---- save records with flags and px/mm for the next steps
    for s in SOURCES:
        save_records(recs[s], INTERIM / f"records_audit_{s}.jsonl")
    write_json(summary, OUT / "audit_summary.json")
    print("done")


if __name__ == "__main__":
    main()
