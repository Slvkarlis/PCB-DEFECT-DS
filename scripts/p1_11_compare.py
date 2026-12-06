"""Evaluate every finished Part-1 experiment on the VALIDATION split (full images, tiled pipeline at
the training scale factors) and gather one comparison table (ablations are chosen on validation).

Columns per experiment and source: mAP50 / mAP50-95 over annotated classes, class-agnostic AP50 / AP10,
recall at conf 0.25 (IoU 0.5 and 0.1), FP per image, recall of small defects (< 32 px apparent),
clean-board false-alarm rate. The baseline seeds (E001, E010, E011) give the run-to-run spread.
Output: results/partie1/ablations_val.csv (+ _long.csv). Since 2026-11-12 with the corrected merge (D016).
Run   : ./.venv/Scripts/python.exe -I scripts/p1_11_compare.py [--split val] [--only E001,E002]
"""
from __future__ import annotations

import argparse
import subprocess
import sys

import numpy as np
import pandas as pd

from pcbdet.common.paths import EXPERIMENTS, REPORTS, ROOT, ensure_dir

P1 = ["E001", "E002", "E003", "E004", "E005", "E006", "E007", "E008", "E009", "E010", "E011", "E012", "E013"]
MR = 0.8  # corrected tile merge (D016); 0 = old rule


def ensure_eval(exp_id: str, split: str) -> pd.DataFrame | None:
    exp = sorted(EXPERIMENTS.glob(f"{exp_id}_*"))
    if not exp or not (exp[0] / "train" / "weights" / "best.pt").exists() or not (exp[0] / "train_summary.json").exists():
        return None
    f = exp[0] / "eval" / (f"{split}_tiled_mr{MR:g}_dspcbsd-pku-deeppcb.csv" if MR > 0 else f"{split}_tiled_dspcbsd-pku-deeppcb.csv")
    if not f.exists():
        subprocess.run([sys.executable, "-I", str(ROOT / "scripts" / "p1_05_evaluate.py"), "--exp", exp_id, "--split", split, "--merge-ratio", str(MR)],
                       check=True)
    return pd.read_csv(f)


def summarise(exp_id: str, df: pd.DataFrame) -> list[dict]:
    rows = []
    for s, d in df.groupby("source", sort=False):
        m = d[(d.scope == "mean") & (d["size"] == "all")]
        a = d[(d.scope == "agnostic") & (d["size"] == "all")]
        sm = d[(d.scope == "agnostic") & (d["size"].isin(["tiny<16", "small16-32"]))]
        im = d[d.scope == "image"]
        small_r = float(np.average(sm.R50_op, weights=sm.n_gt)) if len(sm) and sm.n_gt.sum() else np.nan
        rows.append(dict(exp=exp_id, source=s, mAP50=m.AP50.iloc[0] if len(m) else np.nan,
                         mAP50_95=m.AP50_95.iloc[0] if len(m) else np.nan,
                         agn_AP50=a.AP50.iloc[0] if len(a) else np.nan, agn_AP10=a.AP10.iloc[0] if len(a) else np.nan,
                         R50=a.R50_op.iloc[0] if len(a) else np.nan, R10=a.R10_op.iloc[0] if len(a) else np.nan,
                         P50=a.P50_op.iloc[0] if len(a) else np.nan, FP_img=a.FPimg50_op.iloc[0] if len(a) else np.nan,
                         R50_small=small_r, clean_FA=im.clean_false_alarm_op.iloc[0] if len(im) else np.nan))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    ids = a.only.split(",") if a.only else P1
    rows = []
    for e in ids:
        df = ensure_eval(e, a.split)
        if df is not None:
            rows += summarise(e, df)
    if not rows:
        print("nothing to compare yet")
        return
    long = pd.DataFrame(rows)
    out = ensure_dir(REPORTS / "partie1")
    long.to_csv(out / f"ablations_{a.split}_long.csv", index=False)
    wide = long.pivot_table(index="exp", columns="source", values=["mAP50", "agn_AP50", "R10", "FP_img", "R50_small"])
    wide.to_csv(out / f"ablations_{a.split}.csv")
    seeds = long[long.exp.isin(["E001", "E010", "E011"])]
    if seeds.exp.nunique() > 1:
        spread = seeds.groupby("source")[["mAP50", "agn_AP50", "R10"]].agg(["mean", "std"]).round(4)
        spread.to_csv(out / f"baseline_seed_spread_{a.split}.csv")
        print("baseline spread over seeds:\n", spread)
    pd.set_option("display.width", 220)
    print(long.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
