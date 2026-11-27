"""Platform phase F/PCBA: unsupervised anomaly detection on VisA pcb1..pcb4 (Colab GPU) + CPU export.

Same protocol as Part 2 (scripts/p2_10_anomaly.py, records_visa.jsonl): train on NORMAL images only,
metrics on the official test set (halves A + B) and on half B, thresholds chosen on half A.
Methods, all on the same frozen WideResNet50 features (layer2+3, 256x256, 1024 dims, 32x32 patches):
  P10   PatchCore, coreset 10 %   (reproduces E100, the Part 2 reference)
  P01   PatchCore, coreset 1 %    (deployable on CPU: memory bank 10x smaller)
        -> k-center greedy is sequential, so the 1 % bank is exactly the first 1 % of the 10 % selection
  PADIM PaDiM (Defard et al. 2021): one Gaussian per patch position, Mahalanobis distance,
        200 random feature dimensions (as in the paper's dimensionality reduction)
EfficientAD is run separately (scripts/plat_21_efficientad.py, anomalib).

Export (P01, for the platform, no PyTorch needed at inference):
  pcba_backbone.onnx         image (1,3,256,256) normalised -> features (1,1024,32,32); the channel
                             "adaptive average pooling" 1536->1024 is replaced by its exact linear matrix
  <cat>/bank.npy (fp16), <cat>/model.json (thresholds chosen on half A), <cat>/reference.jpg (for product
  identification), parity/<cat>_*.png (256x256 model inputs + PyTorch scores, to check the CPU path)
Run (Colab): python scripts/plat_20_pcba_anomaly.py --out /content/out
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from pcbdet.anomaly import metrics as M
from pcbdet.anomaly.features import WRN50Features, to_tensor
from pcbdet.anomaly.patchcore import greedy_coreset, nn_distance
from pcbdet.common.paths import INTERIM, ROOT
from pcbdet.data.records import load_records

SIZE, MAP, SIGMA = 256, 256, 4.0
CATS = ["pcb1", "pcb2", "pcb3", "pcb4"]


def load(recs, size=SIZE):
    return [cv2.resize(cv2.imread(str(r.abspath)), (size, size), interpolation=cv2.INTER_AREA) for r in recs]


def mask(r):
    if not r.meta.get("mask"):
        return np.zeros((MAP, MAP), np.uint8)
    m = cv2.imread(str(ROOT / r.meta["mask"]), cv2.IMREAD_GRAYSCALE)
    return (cv2.resize((m > 0).astype(np.uint8), (MAP, MAP), interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8)


@torch.no_grad()
def feats(ext, imgs, batch=16) -> torch.Tensor:
    return torch.cat([ext(to_tensor(imgs[i:i + batch], (SIZE, SIZE))).half().cpu() for i in range(0, len(imgs), batch)])


def to_maps(d: torch.Tensor) -> tuple[np.ndarray, list[np.ndarray]]:
    """(N,h,w) patch distances -> image scores (max) + blurred maps at MAP x MAP."""
    scores = d.flatten(1).max(1).values.cpu().numpy()
    up = F.interpolate(d[:, None].float(), size=(MAP, MAP), mode="bilinear", align_corners=False)[:, 0].cpu().numpy()
    return scores, [cv2.GaussianBlur(m, (0, 0), SIGMA) for m in up]


def evaluate(scores, maps, masks, labels, halves) -> dict:
    def sub(k):
        return dict(I_AUROC=M.image_auroc(scores[k], labels[k]), P_AUROC=M.pixel_auroc([maps[i] for i in np.where(k)[0]], [masks[i] for i in np.where(k)[0]]),
                    PRO=M.pro_auc([maps[i] for i in np.where(k)[0]], [masks[i] for i in np.where(k)[0]]), n=int(k.sum()), n_anom=int(labels[k].sum()))
    a, b = halves == "test_a", halves == "test_b"
    out = {"official_test": sub(np.ones(len(labels), bool)), "half_B": sub(b)}
    sa, la = scores[a], labels[a]
    for name, t in {"fpr5_on_A_normals": M.threshold_for_fpr(sa[la == 0], 0.05), "recall95_on_A": M.threshold_for_tpr(sa, la, 0.95)}.items():
        pb = scores[b] >= t
        out[f"B_at_{name}"] = dict(threshold=float(t), recall=float(pb[labels[b] == 1].mean()), fpr=float(pb[labels[b] == 0].mean()))
    return out


class ExportBackbone(torch.nn.Module):
    """WRN50Features with the channel adaptive pooling written as a fixed 1x1 convolution (exactly equal)."""

    def __init__(self, ext: WRN50Features):
        super().__init__()
        self.stem, self.layer2, self.layer3 = ext.stem, ext.layer2, ext.layer3
        eye = torch.eye(1536)[:, None, :]                                   # (1536, 1, 1536)
        W = F.adaptive_avg_pool1d(eye, ext.dim)[:, 0, :]                    # (1536 in, 1024 out)
        self.pool = torch.nn.Conv2d(1536, ext.dim, 1, bias=False)
        self.pool.weight.data = W.T[:, :, None, None].contiguous()

    def forward(self, x):
        f1 = self.layer2(self.stem(x))
        f2 = self.layer3(f1)
        f1 = F.avg_pool2d(f1, 3, 1, 1)
        f2 = F.interpolate(F.avg_pool2d(f2, 3, 1, 1), size=f1.shape[-2:], mode="bilinear", align_corners=False)
        return self.pool(torch.cat([f1, f2], 1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "experiments/PCBA"))
    ap.add_argument("--cats", default=",".join(CATS))
    a = ap.parse_args()
    out = Path(a.out)
    (out / "export").mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    np.random.seed(0)
    recs_all = load_records(INTERIM / "records_visa.jsonl")
    ext = WRN50Features(dim=1024)
    summary = {}
    for cat in a.cats.split(","):
        t0 = time.time()
        recs = [r for r in recs_all if r.meta["category"] == cat]
        train = [r for r in recs if r.split == "train"]
        test = [r for r in recs if r.split in ("test_a", "test_b")]
        labels = np.array([r.meta["label"] == "anomaly" for r in test], int)
        halves = np.array([r.split for r in test])
        masks = [mask(r) for r in test]
        ftr = feats(ext, load(train))                       # (N,1024,32,32) fp16, CPU
        n, c, h, w = ftr.shape
        flat = ftr.permute(0, 2, 3, 1).reshape(-1, c)
        t_feat = time.time() - t0
        k10 = int(round(0.10 * len(flat)))
        sel = greedy_coreset(flat, k10, seed=0)              # ordered selection
        t_core = time.time() - t0 - t_feat
        timgs = load(test)
        fte = feats(ext, timgs).float()
        q = fte.permute(0, 2, 3, 1).reshape(-1, c).cuda()
        res = {}
        for name, k in (("P10", k10), ("P01", int(round(0.01 * len(flat))))):
            bank = flat[sel[:k]].float().cuda()
            t1 = time.time()
            d = nn_distance(q, bank).reshape(len(test), h, w)
            sc, mp = to_maps(d)
            res[name] = evaluate(sc, mp, masks, labels, halves)
            res[name].update(bank_size=int(k), test_s_per_img_gpu=round((time.time() - t1) / len(test), 4))
            if name == "P01":
                pmed = d.flatten(1).median(1).values.cpu().numpy()
                other = {}
                for oc in CATS:                                  # median patch distance of the OTHER products' photos
                    if oc != cat:
                        orec = [r for r in recs_all if r.meta["category"] == oc and r.split == "test_a" and r.meta["label"] == "normal"][:20]
                        of = feats(ext, load(orec)).float()
                        od = nn_distance(of.permute(0, 2, 3, 1).reshape(-1, c).cuda(), bank).reshape(len(orec), h, w)
                        other[oc] = float(od.flatten(1).median(1).values.min())
                ed = out / "export" / cat
                ed.mkdir(parents=True, exist_ok=True)
                np.save(ed / "bank.npy", bank.cpu().numpy().astype(np.float16))
                meta = {"category": cat, "method": "PatchCore WRN50 layer2+3, 256 px, coreset 1 %", "input": SIZE, "feat_hw": [h, w],
                        "sigma": SIGMA, "image_score": "max patch NN distance",
                        "threshold": res[name]["B_at_fpr5_on_A_normals"]["threshold"],
                        "threshold_rule": "5 % of half-A normal images above (chosen on half A)",
                        "threshold_recall95": res[name]["B_at_recall95_on_A"]["threshold"],
                        "normal_score_median_A": float(np.median(sc[(halves == "test_a") & (labels == 0)])),
                        # median patch distance per image: used by the platform to recognise the product (a photo of
                        # another board has a much larger median distance to this memory bank)
                        "patch_median_normal_A": [float(v) for v in np.percentile(pmed[(halves == "test_a") & (labels == 0)], [50, 95, 100])],
                        "patch_median_other_products_min": other,
                        "patch_median_anomaly_A": [float(v) for v in np.percentile(pmed[(halves == "test_a") & (labels == 1)], [50, 95, 100])],
                        "metrics": {k: v for k, v in res[name].items()}}
                (ed / "model.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
                ref = cv2.imread(str(train[0].abspath))
                s = 1024 / max(ref.shape[:2])
                cv2.imwrite(str(ed / "reference.jpg"), cv2.resize(ref, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 92])
                pd = out / "export" / "parity"
                pd.mkdir(exist_ok=True)
                bi = np.where(halves == "test_b")[0]
                pick = list(bi[labels[bi] == 0][:2]) + list(bi[labels[bi] == 1][:2])
                par = []
                for i in pick:
                    fn = f"{cat}_{'anomalie' if labels[i] else 'normal'}_{Path(test[i].path).stem}.png"
                    cv2.imwrite(str(pd / fn), timgs[i])
                    par.append({"file": fn, "torch_score": float(sc[i]), "label": int(labels[i])})
                    if labels[i] and not (pd / f"{cat}_demo_anomalie.jpg").exists():   # one full photo for the demo
                        full = cv2.imread(str(test[i].abspath))
                        cv2.imwrite(str(pd / f"{cat}_demo_anomalie.jpg"), full, [cv2.IMWRITE_JPEG_QUALITY, 92])
                (pd / f"{cat}.json").write_text(json.dumps(par, indent=1), encoding="utf-8")
            del bank
        # PaDiM: Gaussian per position on 200 random dims
        g = torch.Generator().manual_seed(0)
        dims = torch.randperm(c, generator=g)[:200]
        X = ftr[:, dims].float().cuda()                       # (N,200,h,w)
        mu = X.mean(0)                                        # (200,h,w)
        Xc = (X - mu).permute(2, 3, 0, 1).reshape(h * w, n, 200)
        cov = torch.einsum("pni,pnj->pij", Xc, Xc) / (n - 1) + 0.01 * torch.eye(200, device="cuda")
        icov = torch.linalg.inv(cov.double().cpu()).float().cuda()  # (h*w,200,200); on CPU: the batched GPU inverse (MAGMA) crashed on Colab
        T = fte[:, dims].cuda() - mu                           # (Nt,200,h,w)
        Tp = T.permute(2, 3, 0, 1).reshape(h * w, len(test), 200)
        md = torch.einsum("pni,pij,pnj->pn", Tp, icov, Tp).clamp_min(0).sqrt().T.reshape(len(test), h, w)
        sc, mp = to_maps(md)
        res["PADIM"] = evaluate(sc, mp, masks, labels, halves)
        del X, Xc, cov, icov, T, Tp
        res["times_s"] = {"features_train": round(t_feat, 1), "coreset_10pct": round(t_core, 1), "total": round(time.time() - t0, 1)}
        summary[cat] = res
        print(cat, json.dumps({m: (res[m]["official_test"]["I_AUROC"], res[m]["half_B"]["I_AUROC"]) for m in ("P10", "P01", "PADIM")}), flush=True)
        torch.cuda.empty_cache()
    cats = a.cats.split(",")
    summary["mean"] = {m: {f"{s}_{k}": float(np.mean([summary[c][m][s][k] for c in cats])) for s in ("official_test", "half_B")
                           for k in ("I_AUROC", "P_AUROC", "PRO")} for m in ("P10", "P01", "PADIM")}
    for m in ("P10", "P01", "PADIM"):
        summary["mean"][m]["B_recall_at_fpr5A"] = float(np.mean([summary[c][m]["B_at_fpr5_on_A_normals"]["recall"] for c in cats]))
        summary["mean"][m]["B_fpr_at_fpr5A"] = float(np.mean([summary[c][m]["B_at_fpr5_on_A_normals"]["fpr"] for c in cats]))
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary["mean"], indent=1))

    # ONNX backbone (shared by the 4 categories) + check against PyTorch
    eb = ExportBackbone(ext).eval().cuda()
    x = to_tensor(timgs[:1], (SIZE, SIZE)).cuda()
    with torch.no_grad():
        ref = ext(x).float().cpu().numpy()
        alt = eb(x).float().cpu().numpy()
    print("export module vs WRN50Features max |diff|:", float(np.abs(ref - alt).max()))
    torch.onnx.export(eb.cpu(), x.cpu(), str(out / "export/pcba_backbone.onnx"), input_names=["image"], output_names=["features"], opset_version=17, dynamo=False)
    import onnxruntime as ort
    o = ort.InferenceSession(str(out / "export/pcba_backbone.onnx"), providers=["CPUExecutionProvider"]).run(None, {"image": x.cpu().numpy()})[0]
    chk = {"torch_vs_export_module": float(np.abs(ref - alt).max()), "torch_vs_onnx": float(np.abs(ref - o).max()), "feature_abs_mean": float(np.abs(ref).mean())}
    (out / "export/onnx_check.json").write_text(json.dumps(chk, indent=1), encoding="utf-8")
    print(chk)


if __name__ == "__main__":
    main()
