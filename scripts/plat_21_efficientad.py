"""EfficientAD (Batzner et al., WACV 2024) on VisA pcb1..pcb4 with anomalib, same records and metric protocol as
scripts/plat_20_pcba_anomaly.py (image level only: I-AUROC on the official test and on half B, threshold on half A).

EfficientAD needs a teacher network distilled on ImageNet: anomalib provides it (and downloads ImageNette for the
"hard" penalty), which is why this method goes through anomalib instead of our own code.
Training budget: --steps per category (the paper uses 70 000; reduced here for a free Colab session -> stated in the
results). Run LAST in the notebook: installing anomalib can change package versions.
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np

from pcbdet.anomaly import metrics as M
from pcbdet.common.paths import INTERIM, ROOT
from pcbdet.data.records import load_records


def layout(recs, root: Path) -> dict:
    """train/good, test/good, test/bad for anomalib's Folder datamodule (image level only: no masks, so anomalib
    never has to interpret VisA's mask format)."""
    for d in ("train/good", "test/good", "test/bad"):
        (root / d).mkdir(parents=True, exist_ok=True)
    key = {}
    for r in recs:
        stem = f"{r.split}_{r.meta['label']}_{Path(r.path).stem}"
        if r.split == "train":
            shutil.copy(r.abspath, root / "train/good" / f"{stem}.jpg")
        elif r.meta["label"] == "normal":
            shutil.copy(r.abspath, root / "test/good" / f"{stem}.jpg")
            key[stem] = (0, r.split)
        else:
            shutil.copy(r.abspath, root / "test/bad" / f"{stem}.jpg")
            key[stem] = (1, r.split)
    return key


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "experiments/PCBA"))
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--cats", default="pcb1,pcb2,pcb3,pcb4")
    ap.add_argument("--work", default="/content", help="scratch folder (Colab: /content; Kaggle: /tmp)")
    a = ap.parse_args()
    import anomalib
    from anomalib.data import Folder
    from anomalib.engine import Engine
    from anomalib.models import EfficientAd
    try:
        from anomalib.data.utils import ValSplitMode
        vmode = ValSplitMode.SAME_AS_TEST
    except Exception:  # noqa: BLE001
        vmode = "same_as_test"
    try:  # the size is an enum (the string "s" is refused by anomalib 2.x)
        from anomalib.models.image.efficient_ad.torch_model import EfficientAdModelSize
    except ImportError:
        from anomalib.models.image.efficient_ad.lightning_model import EfficientAdModelSize
    size_s = EfficientAdModelSize.S
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    recs_all = load_records(INTERIM / "records_visa.jsonl")
    summary = {"anomalib_version": anomalib.__version__, "steps_per_category": a.steps, "paper_steps": 70000}
    for cat in a.cats.split(","):
        t0 = time.time()
        root = Path(a.work) / "effad" / cat
        key = layout([r for r in recs_all if r.meta["category"] == cat], root)
        dm = Folder(name=cat, root=root, normal_dir="train/good", abnormal_dir="test/bad", normal_test_dir="test/good",
                    train_batch_size=1, eval_batch_size=16, num_workers=2, val_split_mode=vmode, seed=0)
        model = EfficientAd(model_size=size_s, imagenet_dir=str(Path(a.work) / "imagenette"), evaluator=False, visualizer=False)
        engine = Engine(max_steps=a.steps, default_root_dir=str(Path(a.work) / "effad_runs" / cat))
        engine.fit(model=model, datamodule=dm)
        preds = engine.predict(model=model, datamodule=dm)
        scores = {}
        for b in preds:
            for p, s in zip(b.image_path, b.pred_score.flatten().tolist()):
                scores[Path(p).stem] = float(s)
        ks = [k for k in key if k in scores]
        sc = np.array([scores[k] for k in ks])
        lab = np.array([key[k][0] for k in ks])
        hv = np.array([key[k][1] for k in ks])
        A, B = hv == "test_a", hv == "test_b"
        t = M.threshold_for_fpr(sc[A & (lab == 0)], 0.05)
        pb = sc[B] >= t
        summary[cat] = {"n_scored": len(ks), "n_expected": len(key),
                        "official_test": {"I_AUROC": M.image_auroc(sc, lab)}, "half_B": {"I_AUROC": M.image_auroc(sc[B], lab[B])},
                        "B_at_fpr5_on_A_normals": {"threshold": t, "recall": float(pb[lab[B] == 1].mean()), "fpr": float(pb[lab[B] == 0].mean())},
                        "minutes": round((time.time() - t0) / 60, 1)}
        print(cat, json.dumps(summary[cat]), flush=True)
        (out / "summary_efficientad.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")   # partial results survive a disconnection
    cats = a.cats.split(",")
    summary["mean"] = {"official_test_I_AUROC": float(np.mean([summary[c]["official_test"]["I_AUROC"] for c in cats])),
                       "half_B_I_AUROC": float(np.mean([summary[c]["half_B"]["I_AUROC"] for c in cats])),
                       "B_recall_at_fpr5A": float(np.mean([summary[c]["B_at_fpr5_on_A_normals"]["recall"] for c in cats])),
                       "B_fpr_at_fpr5A": float(np.mean([summary[c]["B_at_fpr5_on_A_normals"]["fpr"] for c in cats]))}
    (out / "summary_efficientad.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary["mean"], indent=1))


if __name__ == "__main__":
    main()
