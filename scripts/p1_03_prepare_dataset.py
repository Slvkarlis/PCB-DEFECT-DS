"""Step 2b + 3 (Part 1): taxonomy mapping, cleaning, grouped splits, leakage checks,
scale normalisation, tiling (640 px, 20 % overlap, negatives kept), YOLO export, training lists.

Inputs : data/interim/records_audit_<source>.jsonl (from p1_01_audit.py), configs/data_p1.yaml,
         configs/taxonomy.yaml
Outputs: data/interim/records_final_<source>.jsonl   (cleaned, mapped, split, with scale factor)
         data/processed/<name>/{images,labels,lists}/, manifest.csv, dataset_stats.json
         results/audit/split_*.csv, leakage.json
Run    : ./.venv/Scripts/python.exe -I scripts/p1_03_prepare_dataset.py
"""
from __future__ import annotations

import collections
import random
import shutil

import cv2
import numpy as np
import pandas as pd

from pcbdet.common.io import read_yaml, write_json
from pcbdet.common.paths import CONFIGS, INTERIM, PROCESSED, REPORTS, ensure_dir
from pcbdet.common.seed import set_seed
from pcbdet.data import cleaning, splits
from pcbdet.data.export_yolo import build_list, stats_table, write_list, write_tile
from pcbdet.data.records import load_records, save_records
from pcbdet.data.taxonomy import Taxonomy
from pcbdet.data.tiling import collage, resize, tile_image


def build_lists(cfg: dict, out, man: pd.DataFrame) -> dict:
    lists = {}
    lists["val_all"] = write_list(build_list(man, "val", None, cfg["seed"]), out, "val_all")
    lists["test_all"] = write_list(build_list(man, "test", None, cfg["seed"]), out, "test_all")
    for nr in cfg["negative_ratios"]:
        name = "train_negall" if nr is None else f"train_neg{int(round(nr * 100)):02d}"
        lists[name] = write_list(build_list(man, "train", nr, cfg["seed"]), out, name)
    # leave-one-source-out training/validation lists (default negative ratio)
    for held in cfg["train_sources"]:
        keep = [s for s in cfg["train_sources"] if s != held]
        name = f"train_neg{int(round(cfg['default_negative_ratio'] * 100)):02d}_wo_{held}"
        lists[name] = write_list(build_list(man, "train", cfg["default_negative_ratio"], cfg["seed"], keep), out, name)
        name = f"val_all_wo_{held}"
        lists[name] = write_list(build_list(man, "val", None, cfg["seed"], keep), out, name)
    counts = {k: sum(1 for _ in open(v, encoding="utf-8")) for k, v in lists.items()}
    print("lists:", counts)
    return counts


def main() -> None:
    import sys
    cfg = read_yaml(CONFIGS / "data_p1.yaml")
    if "--lists-only" in sys.argv:
        out = PROCESSED / cfg["name"]
        for old in out.glob("list_*.txt"):
            old.unlink()
        build_lists(cfg, out, pd.read_csv(out / "manifest.csv"))
        return
    set_seed(cfg["seed"])
    tax = Taxonomy.load()
    cidx = tax.index
    srcs = cfg["train_sources"] + cfg["external_test"]
    recs = {s: tax.apply(load_records(INTERIM / f"records_audit_{s}.jsonl")) for s in srcs}

    # ---------------------------------------------------------------- cleaning
    clean_stats = {s: cleaning.clean(recs[s]) for s in srcs}
    print("cleaning:", clean_stats)

    # ---------------------------------------------------------------- splits
    sc = cfg["splits"]
    splits.assign_fixed(recs["pku"], sc["pku"]["test"], sc["pku"]["val"])
    splits.assign_fixed(recs["deeppcb"], sc["deeppcb"]["test"], sc["deeppcb"]["val"])
    h = np.load(INTERIM / "phash_dspcbsd.npy")  # same order as records (audit kept the order)
    assert len(h) == len(recs["dspcbsd"])
    splits.phash_groups(recs["dspcbsd"], h, sc["dspcbsd"]["phash_max_dist"], prefix="ds_cluster_")
    splits.stratified_group_split(recs["dspcbsd"], sc["dspcbsd"]["fractions"], seed=cfg["seed"])
    for r in recs["pcbdefect"]:
        r.split = "test"

    # ---------------------------------------------------------------- leakage checks
    leak = {}
    for s in srcs:
        hs = None
        if s == "dspcbsd":
            hs = h
        leak[s] = splits.leakage_report(recs[s], hs, max_dist=sc["dspcbsd"]["phash_max_dist"])
    # PKU: images of one board are near-identical by construction -> recheck with hashes too
    hp = np.load(INTERIM / "phash_pku.npy")
    pku_imgs = [r for r in recs["pku"] if not r.meta.get("template")]
    leak["pku"]["cross_split_pairs_phash_le_4"] = splits.leakage_report(pku_imgs, hp, 4)["cross_split_pairs_phash_le_4"]
    hd = np.load(INTERIM / "phash_deeppcb.npy")
    dp_imgs = [r for r in recs["deeppcb"] if not r.meta.get("template")]
    leak["deeppcb"]["cross_split_pairs_phash_le_4"] = splits.leakage_report(dp_imgs, hd, 4)["cross_split_pairs_phash_le_4"]
    print("leakage:", leak)
    write_json(leak, REPORTS / "audit" / "leakage.json")

    # split tables (images, boxes per class)
    rows = []
    for s in srcs:
        for r in recs[s]:
            rows.append(dict(source=s, split=r.split, template=bool(r.meta.get("template")), n=len(r.kept_boxes())))
            r.meta["scale_factor"] = cfg["scale_factors"].get(s)
    df = pd.DataFrame(rows)
    t1 = df.groupby(["source", "split"]).agg(images=("n", "size"), templates=("template", "sum"), boxes=("n", "sum"))
    t1.to_csv(REPORTS / "audit" / "split_images.csv")
    print(t1)
    brow = [dict(source=s, split=r.split, cls=b.cls) for s in srcs for r in recs[s] for b in r.kept_boxes()]
    t2 = pd.DataFrame(brow).pivot_table(index="cls", columns=["source", "split"], aggfunc="size", fill_value=0)
    t2.to_csv(REPORTS / "audit" / "split_classes.csv")
    print(t2)
    for s in srcs:
        save_records(recs[s], INTERIM / f"records_final_{s}.jsonl")

    # ---------------------------------------------------------------- tiling + export
    out = PROCESSED / cfg["name"]
    if out.exists():
        shutil.rmtree(out)
    ensure_dir(out)
    manifest = []
    T, OV, MV, Q = cfg["tile"], cfg["overlap"], cfg["min_visible"], cfg["jpeg_quality"]

    def base(r, s):
        return dict(source=s, image_id=r.image_id, template=bool(r.meta.get("template")), scale=cfg["scale_factors"][s])

    # PKU + DeepPCB: rescale then sliding-window tiles
    for s in ("pku", "deeppcb"):
        f = cfg["scale_factors"][s]
        for r in recs[s]:
            img = cv2.imread(str(r.abspath), cv2.IMREAD_COLOR)
            img = resize(img, f)
            bx = r.boxes_array() * f
            tiles = tile_image(img, bx, r.classes(), tile=T, overlap=OV, min_visible=MV, base_meta=base(r, s))
            stem = r.image_id.split("/", 1)[1]
            for t in tiles:
                tid = f"{s}__{stem}__x{t.meta['x0']}_y{t.meta['y0']}"
                row = write_tile(t, tid, r.split, out, cidx, Q)
                row.update(source=s, image_ids=r.image_id, template=t.meta["template"], scale=f,
                           x0=t.meta["x0"], y0=t.meta["y0"])
                manifest.append(row)
        print("tiled", s, len(manifest))

    # DsPCBSD+: rescale crops and pack them 2x2 into collages (per split, seeded shuffle)
    f = cfg["scale_factors"]["dspcbsd"]
    cell = cfg["collage_cell"]
    by_split = collections.defaultdict(list)
    for r in recs["dspcbsd"]:
        by_split[r.split].append(r)
    for split, rs in by_split.items():
        rng = random.Random(cfg["seed"])
        rs = sorted(rs, key=lambda r: r.image_id)
        rng.shuffle(rs)
        for k in range(0, len(rs), 4):
            items = []
            for r in rs[k:k + 4]:
                img = resize(cv2.imread(str(r.abspath), cv2.IMREAD_COLOR), f)
                items.append((img, r.boxes_array() * f, r.classes(), {"image_id": r.image_id}))
            t = collage(items, cell=cell, grid=T // cell)
            tid = f"dspcbsd__collage_{split}_{k // 4:05d}"
            row = write_tile(t, tid, split, out, cidx, Q)
            row.update(source="dspcbsd", image_ids="|".join(m["image_id"] for m in t.meta["members"]),
                       template=False, scale=f, x0=0, y0=0)
            manifest.append(row)
    print("tiled dspcbsd", len(manifest))
    man = pd.DataFrame(manifest)
    man.to_csv(out / "manifest.csv", index=False)
    st = stats_table(man)
    print(st)
    st.to_csv(out / "tile_stats.csv")

    # ---------------------------------------------------------------- training / validation lists
    counts = build_lists(cfg, out, man)
    write_json({"clean": clean_stats, "leakage": leak, "lists": counts, "tile_stats": st.reset_index().to_dict(orient="records"),
                "names": tax.classes}, out / "dataset_stats.json")


if __name__ == "__main__":
    main()
