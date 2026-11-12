"""Train one or several experiments sequentially (a simple GPU queue).

Usage: ./.venv/Scripts/python.exe -I scripts/train.py configs/experiments/E001_baseline_yolo11s.yaml [more.yaml ...] [--resume]
An experiment whose train_summary.json already exists is skipped (so the queue can be re-launched).
"""
from __future__ import annotations

import sys
import time
import traceback

from pcbdet.common.io import read_yaml
from pcbdet.train.yolo_train import exp_dir_of, run


def main() -> None:
    cfgs = [a for a in sys.argv[1:] if not a.startswith("--")]
    resume = "--resume" in sys.argv
    for c in cfgs:
        cfg = read_yaml(c)
        out = exp_dir_of(cfg)
        if (out / "train_summary.json").exists():
            print(f"[skip] {cfg['id']} already trained", flush=True)
            continue
        # auto-resume an interrupted run (e.g. Colab disconnection): last.pt exists but no summary
        resume_this = resume or (out / "train" / "weights" / "last.pt").exists()
        t0 = time.time()
        print(f"[start] {cfg['id']} {cfg['name']}", flush=True)
        try:
            run(c, resume=resume_this)
            print(f"[done] {cfg['id']} in {(time.time() - t0) / 60:.1f} min", flush=True)
        except Exception:  # keep the queue going, but log loudly
            traceback.print_exc()
            print(f"[FAILED] {cfg['id']}", flush=True)


if __name__ == "__main__":
    main()
