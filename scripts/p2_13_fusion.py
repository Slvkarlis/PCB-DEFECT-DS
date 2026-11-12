"""Part 2, step 13: combine the three PCBA approaches on VisA (fit on half A, report on half B).

Inputs (npz per category, same image order):  anomaly detection (E100/E101/E102), reference (E120),
supervised segmentation (E110). Scores and maps of each method are standardised with the statistics
of the NORMAL images of half A (z-scores), which makes them comparable.
Fusion rules evaluated:
  OR        : alarm if any method exceeds its own threshold (each set on half A for 95 % recall)
  mean / max: average / maximum of the standardised scores (and maps)
  logistic  : logistic regression on the standardised image scores, fitted on half A
Report: I-AUROC, P-AUROC, PRO on half B; recall / false-alarm rate at the operating point chosen on
half A; recall per anomaly type; complementarity (which anomalies only one method finds).
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from pcbdet.anomaly import metrics as M
from pcbdet.common.paths import EXPERIMENTS, INTERIM, PROCESSED, REPORTS, ensure_dir
from pcbdet.data.records import load_records

CATS = ["pcb1", "pcb2", "pcb3", "pcb4"]


def load_method(exp_prefix: str, cat: str) -> dict:
    exp = sorted(EXPERIMENTS.glob(f"{exp_prefix}_*"))[0]
    d = np.load(exp / f"{cat}_outputs.npz", allow_pickle=False)
    return {k: d[k] for k in d.files}


def standardise(scores, maps, labels, halves):
    nA = (halves == "test_a") & (labels == 0)
    mu, sd = scores[nA].mean(), scores[nA].std() + 1e-6
    m = maps.astype(np.float32)
    pm = m[nA].reshape(nA.sum(), -1)
    pmu, psd = pm.mean(), pm.std() + 1e-6
    return (scores - mu) / sd, (m - pmu) / psd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--anomaly", default="E100", help="anomaly-detection experiment to use (E100/E101/E102)")
    a = ap.parse_args()
    methods = {"anomalie": a.anomaly, "reference": "E120", "supervise": "E110"}
    recs = {r.image_id: r for r in load_records(INTERIM / "records_visa.jsonl")}
    seg_val_ids = set()
    for line in (PROCESSED / "p2_visa_seg" / "list_val.txt").read_text(encoding="utf-8").split():
        stem = line.rsplit("/", 1)[-1].rsplit("__x", 1)[0]
        seg_val_ids.add(stem.replace("__", "/"))
    import cv2
    from pcbdet.common.paths import ROOT

    # ---- pass 1: per category, standardised scores/maps (statistics of the fit-set normals)
    per = {}
    for cat in CATS:
        data = {k: load_method(v, cat) for k, v in methods.items()}
        ids = data["anomalie"]["image_ids"]
        for k in data:
            assert (data[k]["image_ids"] == ids).all(), f"image order differs for {k}"
        labels, halves = data["anomalie"]["labels"], data["anomalie"]["halves"]
        # E110 (supervised) was TRAINED on 80 % of half A: its scores there are in-sample and would
        # flatter it. Everything that is fitted (standardisation, thresholds, logistic weights) therefore
        # uses only the half-A images E110 never trained on (its own validation images, ~20 per board).
        A = (halves == "test_a") & np.isin(ids.astype(str), sorted(seg_val_ids))
        B = halves == "test_b"
        halves = np.where(A, "test_a", np.where(B, "test_b", "excluded"))
        masks = []
        for i in ids:
            r = recs[str(i)]
            if r.meta.get("mask"):
                mm = cv2.imread(str(ROOT / r.meta["mask"]), cv2.IMREAD_GRAYSCALE)
                masks.append(cv2.resize((mm > 0).astype(np.uint8), (256, 256), interpolation=cv2.INTER_NEAREST))
            else:
                masks.append(np.zeros((256, 256), np.uint8))
        Z, ZM = {}, {}
        for k, d in data.items():
            Z[k], ZM[k] = standardise(d["scores"], d["maps"], labels, halves)
        per[cat] = dict(ids=ids, labels=labels, A=A, B=B, masks=np.stack(masks), Z=Z, ZM=ZM)

    def combos_of(Z, ZM):
        c = {k: (Z[k], ZM[k]) for k in methods}
        c["mean3"] = (np.mean([Z[k] for k in Z], 0), np.mean([ZM[k] for k in ZM], 0))
        c["max3"] = (np.max([Z[k] for k in Z], 0), np.max([ZM[k] for k in ZM], 0))
        c["anomalie+supervise"] = (np.mean([Z["anomalie"], Z["supervise"]], 0), np.mean([ZM["anomalie"], ZM["supervise"]], 0))
        return c

    # ---- pass 2: ONE logistic model and ONE threshold per method, fitted on the pooled fit set of the
    # 4 boards (z-scores are comparable across boards); 10 anomalies per board alone are too few.
    XA = np.concatenate([np.stack([per[c]["Z"][k] for k in methods], 1)[per[c]["A"]] for c in CATS])
    yA = np.concatenate([per[c]["labels"][per[c]["A"]] for c in CATS])
    lr = LogisticRegression(C=1.0, class_weight="balanced").fit(XA, yA)
    for c in CATS:
        X = np.stack([per[c]["Z"][k] for k in methods], 1)
        per[c]["combos"] = combos_of(per[c]["Z"], per[c]["ZM"])
        per[c]["combos"]["logistic"] = (lr.decision_function(X), np.max([per[c]["ZM"][k] for k in methods], 0))
    names = list(per[CATS[0]]["combos"])
    thr = {n: M.threshold_for_tpr(np.concatenate([per[c]["combos"][n][0][per[c]["A"]] for c in CATS]), yA, 0.95) for n in names}

    rows, type_rows, comp_rows = [], [], []
    for cat in CATS:
        P = per[cat]
        ids, labels, A, B, masks = P["ids"], P["labels"], P["A"], P["B"], P["masks"]
        for name, (s, mp) in P["combos"].items():
            pb = s[B] >= thr[name]
            rows.append(dict(category=cat, method=name, I_AUROC=M.image_auroc(s[B], labels[B]),
                             P_AUROC=M.pixel_auroc(list(mp[B]), list(masks[B])), PRO=M.pro_auc(list(mp[B]), list(masks[B])),
                             recall_B=float(pb[labels[B] == 1].mean()), false_alarm_B=float(pb[labels[B] == 0].mean())))
            for t in sorted({tt for i in ids[B] for tt in recs[str(i)].meta["types"]}):
                sel = np.array([t in recs[str(i)].meta["types"] for i in ids]) & B
                if sel.sum():
                    type_rows.append(dict(category=cat, method=name, type=t, n=int(sel.sum()), recall=float((s[sel] >= thr[name]).mean())))
        found = {k: (P["Z"][k] >= thr[k]) & B & (labels == 1) for k in methods}
        or_flag = np.any([P["Z"][k] >= thr[k] for k in methods], 0)
        rows.append(dict(category=cat, method="OR(3 seuils)", I_AUROC=np.nan, P_AUROC=np.nan, PRO=np.nan,
                         recall_B=float(or_flag[B & (labels == 1)].mean()), false_alarm_B=float(or_flag[B & (labels == 0)].mean())))
        anomalous_B = B & (labels == 1)
        comp_rows.append(dict(category=cat, n_anomalous_B=int(anomalous_B.sum()), n_normal_B=int((B & (labels == 0)).sum()),
                              **{f"only_{k}": int((found[k] & ~np.any([found[j] for j in methods if j != k], 0)).sum()) for k in methods},
                              found_by_none=int((anomalous_B & ~np.any(list(found.values()), 0)).sum()),
                              found_by_all=int(np.all(list(found.values()), 0).sum())))
    print("fit set:", len(yA), "images,", int(yA.sum()), "anomalous; logistic weights", dict(zip(methods, lr.coef_[0].round(2))))
    out = ensure_dir(REPORTS / "partie2")
    df = pd.DataFrame(rows)
    df.to_csv(out / f"fusion_{a.anomaly}.csv", index=False)
    mean = df.groupby("method", sort=False)[["I_AUROC", "P_AUROC", "PRO", "recall_B", "false_alarm_B"]].mean().round(4)
    mean.to_csv(out / f"fusion_{a.anomaly}_mean.csv")
    pd.DataFrame(type_rows).to_csv(out / f"fusion_{a.anomaly}_by_type.csv", index=False)
    pd.DataFrame(comp_rows).to_csv(out / f"fusion_{a.anomaly}_complementarity.csv", index=False)
    print(mean.to_string())
    print(pd.DataFrame(comp_rows).to_string(index=False))


if __name__ == "__main__":
    main()
