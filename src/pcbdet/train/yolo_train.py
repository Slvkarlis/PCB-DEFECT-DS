"""Run one numbered experiment from a YAML config (Ultralytics YOLO / RT-DETR).

Every experiment directory contains: config.yaml (copied), data.yaml, env.json (versions, GPU),
train/ (Ultralytics outputs: weights/best.pt, results.csv, args.yaml) and train_summary.json.
"""
from __future__ import annotations

import json
import platform
import shutil
import time
from pathlib import Path

import pandas as pd

from pcbdet.common.io import read_yaml, write_json, write_yaml
from pcbdet.common.paths import EXPERIMENTS, PROCESSED, ROOT, ensure_dir
from pcbdet.common.seed import set_seed
from pcbdet.data.taxonomy import Taxonomy
from pcbdet.train.augment import HYP, preset

PRETRAINED_DIR = ROOT / "models" / "pretrained"


def exp_dir_of(cfg: dict) -> Path:
    return EXPERIMENTS / f"{cfg['id']}_{cfg['name']}"


def env_info() -> dict:
    import torch
    import ultralytics

    return {
        "python": platform.python_version(), "platform": platform.platform(),
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "ultralytics": ultralytics.__version__,
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def pretrained_path(name: str) -> str:
    """Local path of a pretrained checkpoint, downloaded into models/pretrained/ if needed."""
    from ultralytics.utils.downloads import attempt_download_asset

    if (ROOT / name).exists():  # a project checkpoint (e.g. fine-tuning from results/experiments/E004_.../best.pt)
        return str(ROOT / name)
    ensure_dir(PRETRAINED_DIR)
    local = PRETRAINED_DIR / name
    if not local.exists():
        attempt_download_asset(str(local))
    return str(local)


def build_model(model_cfg: dict):
    from ultralytics import RTDETR, YOLO

    arch = model_cfg["arch"]
    cls = RTDETR if "rtdetr" in arch.lower() else YOLO
    if arch.endswith(".pt"):
        return cls(pretrained_path(arch))
    # architecture yaml (e.g. yolo11s-p2.yaml): build it, then transfer every pretrained tensor whose
    # name and shape match (backbone + first head layers); the new P2 branch starts from scratch.
    model = cls(arch)
    if model_cfg.get("pretrained"):
        model.load(pretrained_path(model_cfg["pretrained"]))
    return model


def make_data_yaml(cfg: dict, out_dir: Path) -> Path:
    d = cfg["data"]
    ds = PROCESSED / d["dataset"]
    if d.get("kind") == "folder":  # classification: Ultralytics takes the folder with train/ val/ test/
        return ds
    names = d.get("names") or Taxonomy.load().classes
    y = {"path": str(ds.resolve()).replace("\\", "/"),
         "train": f"list_{d['train_list']}.txt", "val": f"list_{d['val_list']}.txt",
         "names": {i: n for i, n in enumerate(names)}}
    p = out_dir / "data.yaml"
    write_yaml(y, p)
    return p


def run(cfg_path: str | Path, resume: bool = False) -> Path:
    cfg = read_yaml(cfg_path)
    out = ensure_dir(exp_dir_of(cfg))
    write_yaml(cfg, out / "config.yaml")
    write_json(env_info(), out / "env.json")
    data_yaml = make_data_yaml(cfg, out)
    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    train_args = dict(cfg.get("train", {}))
    aug = dict(cfg.get("aug", {}))
    photo = cfg.get("photometric")
    if photo:
        aug.update(HYP.get(photo, {}))
        aug["augmentations"] = preset(photo)
    model = build_model(cfg["model"])
    weights_last = out / "train" / "weights" / "last.pt"
    t0 = time.time()
    if resume and weights_last.exists():
        from ultralytics import RTDETR, YOLO

        cls = RTDETR if "rtdetr" in cfg["model"]["arch"].lower() else YOLO
        cls(str(weights_last)).train(resume=True)
    else:
        model.train(data=str(data_yaml), project=str(out), name="train", exist_ok=True, seed=seed,
                    deterministic=True, plots=True, verbose=False, **train_args, **aug)
    dt = time.time() - t0
    summary = summarize(out, dt)
    write_json(summary, out / "train_summary.json")
    return out


def summarize(out: Path, seconds: float | None = None) -> dict:
    """Best epoch of a run from Ultralytics' results.csv (detection, segmentation or classification)."""
    res = out / "train" / "results.csv"
    s = {"train_seconds": seconds}
    if not res.exists():
        return s
    df = pd.read_csv(res)
    df.columns = [c.strip() for c in df.columns]
    k50, k5095 = "metrics/mAP50(B)", "metrics/mAP50-95(B)"
    if k50 in df.columns:
        fit = 0.1 * df[k50] + 0.9 * df[k5095]
        b = int(fit.idxmax())
        s.update(epochs_run=int(len(df)), best_epoch=int(df.loc[b, "epoch"]), val_mAP50=float(df.loc[b, k50]),
                 val_mAP50_95=float(df.loc[b, k5095]), val_precision=float(df.loc[b, "metrics/precision(B)"]),
                 val_recall=float(df.loc[b, "metrics/recall(B)"]))
        for k in ("metrics/mAP50(M)", "metrics/mAP50-95(M)"):
            if k in df.columns:
                s["val_" + k.split("/")[1].replace("(M)", "_mask")] = float(df.loc[b, k])
    elif "metrics/accuracy_top1" in df.columns:
        b = int(df["metrics/accuracy_top1"].idxmax())
        s.update(epochs_run=int(len(df)), best_epoch=int(df.loc[b, "epoch"]), val_top1=float(df.loc[b, "metrics/accuracy_top1"]))
    return s


if __name__ == "__main__":
    import sys

    print(json.dumps({"out": str(run(sys.argv[1], resume="--resume" in sys.argv))}))
