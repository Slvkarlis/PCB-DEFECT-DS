"""Step 7b (Part 1): few-shot ADAPTATION to a new inspection station (PCB-Defect), protocol D015.

Why: the supervised detector does not transfer to a new acquisition domain (LOSO, PCB-Defect ~0).
The realistic fix is to annotate a few images of the new station and fine-tune. To keep the
measurement honest, PCB-Defect is split BY LAYOUT GROUP (copies of one design never cross splits):
  adapt : layouts used for fine-tuning (~50 images); "adapt10" = 10 images drawn from them
  dev   : layouts used by Ultralytics to pick the best epoch (never the test)
  test  : every remaining layout -> the only numbers reported
Tiles are made at the CALIBRATED deployment factor (median trace-width estimate, labels unused).
"missing_pad" is not a model class: its boxes are painted gray (ignore region) in the training
tiles, so the network is neither taught it nor taught that it is background.
Replay: as many tiles of the original training list (train_neg15) as new tiles, so the model does
not forget DsPCBSD+ / PKU / DeepPCB.

Outputs: data/processed/p1_adapt_pcbdefect/{images,labels}/{adapt,dev}/, list_adapt10.txt,
         list_adapt50.txt, list_dev.txt, split.json  (split.json is the pre-registered split)
"""
from __future__ import annotations

import json
import random

import cv2
import numpy as np

from pcbdet.common.paths import EXPERIMENTS, INTERIM, PROCESSED, ensure_dir
from pcbdet.data.export_yolo import write_tile
from pcbdet.data.records import load_records
from pcbdet.data.taxonomy import Taxonomy
from pcbdet.data.tiling import GRAY, resize, tile_image

SEED = 42
ADAPT_IMAGES = 50   # target size of the adaptation pool
DEV_IMAGES = 15


def make_split(recs) -> dict:
    groups = {}
    for r in recs:
        groups.setdefault(r.group, []).append(r.image_id)
    order = sorted(groups)
    random.Random(SEED).shuffle(order)
    adapt, dev, test = [], [], []
    for g in order:
        if sum(len(groups[x]) for x in adapt) < ADAPT_IMAGES:
            adapt.append(g)
        elif sum(len(groups[x]) for x in dev) < DEV_IMAGES:
            dev.append(g)
        else:
            test.append(g)
    pool = sorted(i for g in adapt for i in groups[g])
    adapt10 = sorted(random.Random(SEED).sample(pool, 10))
    return {"seed": SEED, "adapt_layouts": sorted(adapt), "dev_layouts": sorted(dev), "test_layouts": sorted(test),
            "adapt50_images": pool, "adapt10_images": adapt10,
            "dev_images": sorted(i for g in dev for i in groups[g]),
            "test_images": sorted(i for g in test for i in groups[g])}


def main() -> None:
    tax = Taxonomy.load()
    recs = load_records(INTERIM / "records_final_pcbdefect.jsonl")
    by_id = {r.image_id: r for r in recs}
    out = ensure_dir(PROCESSED / "p1_adapt_pcbdefect")
    sp_path = out / "split.json"
    if sp_path.exists():  # the split is frozen once written
        sp = json.loads(sp_path.read_text(encoding="utf-8"))
    else:
        sp = make_split(recs)
    if "adapt5_images" not in sp:  # nested subsets for the learning curve: 5 c 10 c 25 c 53
        r10 = sorted(sp["adapt10_images"])
        random.Random(SEED).shuffle(r10)
        rest = sorted(set(sp["adapt50_images"]) - set(r10))
        random.Random(SEED).shuffle(rest)
        sp["adapt5_images"] = sorted(r10[:5])
        sp["adapt25_images"] = sorted(r10 + rest[:15])
    sp_path.write_text(json.dumps(sp, indent=1), encoding="utf-8")
    af = json.loads((EXPERIMENTS / "pcbdefect_auto_factors.json").read_text(encoding="utf-8"))
    calib = float(np.nanmedian(list(af.values())))
    print("calibrated factor", round(calib, 4))
    tiles_of = {}
    for split, ids in (("adapt", sp["adapt50_images"]), ("dev", sp["dev_images"])):
        for iid in ids:
            r = by_id[iid]
            img = resize(cv2.imread(str(r.abspath), cv2.IMREAD_COLOR), calib)
            bx, cl = r.boxes_array() * calib, r.classes()
            keep = []
            for b, c in zip(bx, cl):
                if c in tax.index:
                    keep.append(True)
                else:  # unseen class -> ignore region
                    x1, y1, x2, y2 = b.astype(int)
                    img[max(0, y1):y2 + 1, max(0, x1):x2 + 1] = GRAY
                    keep.append(False)
            keep = np.array(keep, bool)
            tiles = tile_image(img, bx[keep], [c for c, k in zip(cl, keep) if k], tile=640, overlap=0.2, min_visible=0.4)
            stem = iid.split("/", 1)[1]
            tiles_of[iid] = []
            for t in tiles:
                row = write_tile(t, f"pcbdefect__{stem}__x{t.meta['x0']}_y{t.meta['y0']}", split, out, tax.index, 95)
                tiles_of[iid].append(row)
    rng = random.Random(SEED)
    old = (PROCESSED / "p1_tiles_v1" / "list_train_neg15.txt").read_text(encoding="utf-8").split()
    old_abs = [str((PROCESSED / "p1_tiles_v1" / p).resolve()).replace("\\", "/") for p in old]
    stats = {}
    for name in ("adapt5", "adapt10", "adapt25", "adapt50"):
        ids = sp[f"{name}_images"]
        new = [str((out / row["path"]).resolve()).replace("\\", "/") for i in ids for row in tiles_of[i]]
        replay = rng.sample(old_abs, len(new))
        lines = new + replay
        rng.shuffle(lines)
        (out / f"list_{name}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        npos = sum(row["n_boxes"] > 0 for i in ids for row in tiles_of[i])
        stats[name] = dict(images=len(ids), new_tiles=len(new), new_positive_tiles=npos, replay_tiles=len(replay))
    dev = [row["path"] for i in sp["dev_images"] for row in tiles_of[i]]
    (out / "list_dev.txt").write_text("\n".join(dev) + "\n", encoding="utf-8")
    stats["dev"] = dict(images=len(sp["dev_images"]), tiles=len(dev))
    stats["test"] = dict(images=len(sp["test_images"]), layouts=len(sp["test_layouts"]))
    (out / "stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    print(json.dumps({k: sp[k] for k in ("adapt_layouts", "dev_layouts", "test_layouts")}))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
