"""Memory-bank anomaly detection (PatchCore and its DINOv2 variant).

Training (only NORMAL images): extract a feature vector for every patch of every image -> "memory
bank" of what normal looks like. Keep a representative subset with greedy k-center selection
("coreset"): each new element is the patch farthest from those already chosen, so rare normal
patterns are kept and redundant ones dropped.
Test: anomaly score of a patch = distance to its nearest neighbour in the memory bank.
Image score = max over patches (PatchCore) or mean of the top-1% patches (AnomalyDINO).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from pcbdet.anomaly.features import to_tensor


def greedy_coreset(feats: torch.Tensor, n_select: int, proj_dim: int = 128, seed: int = 0, device: str = "cuda") -> torch.Tensor:
    """k-center greedy on a random projection (Johnson-Lindenstrauss) of the features. Returns indices.

    Everything stays on the GPU (no .item() inside the loop) so the kernels are queued without
    CPU-GPU synchronisation: ~10x faster than a naive Python loop."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    n, d = feats.shape
    if n_select >= n:
        return torch.arange(n)
    proj = (torch.randn(d, proj_dim, generator=g) / proj_dim ** 0.5).to(device)
    z = torch.empty((n, proj_dim), device=device)
    for i in range(0, n, 262144):  # project in chunks (the fp16 features may not fit on the GPU at once)
        z[i:i + 262144] = feats[i:i + 262144].to(device).float() @ proj
    zz = (z * z).sum(1)
    sel = torch.empty(n_select, dtype=torch.long, device=device)
    sel[0] = int(torch.randint(n, (1,), generator=g))
    cur = sel[0:1]
    mind = (zz - 2 * (z @ z[cur].T).squeeze(1) + zz[cur]).clamp_min_(0)
    import time as _t
    t0 = _t.time()
    for k in range(1, n_select):
        if k % 20000 == 0:
            print(f"    coreset {k}/{n_select} ({_t.time() - t0:.0f} s)", flush=True)
        cur = torch.argmax(mind).view(1)
        sel[k] = cur[0]
        dk = (zz - 2 * (z @ z.index_select(0, cur).T).squeeze(1) + zz.index_select(0, cur)).clamp_min_(0)
        torch.minimum(mind, dk, out=mind)
    return sel.cpu()


def nn_distance(q: torch.Tensor, bank: torch.Tensor, chunk: int = 1024, metric: str = "l2") -> torch.Tensor:
    """Distance of every query row to its nearest bank row (GPU, chunked)."""
    out = []
    for i in range(0, len(q), chunk):
        qq = q[i:i + chunk]
        if metric == "cos":
            d = 1 - qq @ bank.T
        else:
            d = torch.cdist(qq, bank)
        out.append(d.min(1).values)
    return torch.cat(out)


@dataclass
class AnomalyOutput:
    image_scores: np.ndarray       # (N,)
    maps: list[np.ndarray]         # per image, float32 map at the requested output size


class MemoryBankAD:
    def __init__(self, extractor, input_size=(256, 256), coreset_ratio: float = 0.1, metric: str = "l2",
                 image_score: str = "max", blur_sigma: float = 4.0, batch: int = 8, device: str = "cuda", seed: int = 0,
                 patch_subsample: float = 1.0):
        """patch_subsample < 1 keeps a random fraction of the patches of each training image BEFORE the
        coreset (needed at 512 px where all patches would take ~7.5 GB of RAM)."""
        self.subsample = patch_subsample
        self.ext, self.size, self.ratio, self.metric = extractor, input_size, coreset_ratio, metric
        self.image_score, self.sigma, self.batch, self.device, self.seed = image_score, blur_sigma, batch, device, seed
        self.bank = None

    def _features(self, imgs: list[np.ndarray]) -> torch.Tensor:
        """Flattened (n_patches, C) half-precision features of all images (optionally subsampled)."""
        g = torch.Generator().manual_seed(self.seed)
        fs = []
        for i in range(0, len(imgs), self.batch):
            f = self.ext(to_tensor(imgs[i:i + self.batch], self.size))
            n, c, h, w = f.shape
            self.feat_hw = (h, w)
            flat = f.permute(0, 2, 3, 1).reshape(-1, c).half().cpu()
            if self.subsample < 1.0:
                keep = torch.randperm(len(flat), generator=g)[: int(round(self.subsample * len(flat)))]
                flat = flat[keep]
            fs.append(flat)
        return torch.cat(fs)

    def fit(self, imgs: list[np.ndarray]) -> "MemoryBankAD":
        flat = self._features(imgs)
        h, w = self.feat_hw
        k = max(1, int(round(self.ratio * len(flat))))
        idx = greedy_coreset(flat, k, seed=self.seed, device=self.device)
        self.bank = flat[idx].float().to(self.device)
        return self

    def predict(self, imgs: list[np.ndarray], out_size: tuple[int, int] | None = None) -> AnomalyOutput:
        scores, maps = [], []
        for i in range(0, len(imgs), self.batch):
            batch = imgs[i:i + self.batch]
            f = self.ext(to_tensor(batch, self.size)).float()
            n, c, h, w = f.shape
            d = nn_distance(f.permute(0, 2, 3, 1).reshape(-1, c), self.bank, metric=self.metric).reshape(n, h, w)
            for k in range(n):
                pm = d[k]
                if self.image_score == "max":
                    s = float(pm.max())
                else:  # mean of top 1 % patches
                    v = pm.flatten()
                    s = float(v.topk(max(1, int(0.01 * len(v)))).values.mean())
                scores.append(s)
                H, W = out_size or batch[k].shape[:2]
                m = F.interpolate(pm[None, None], size=(H, W), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
                if self.sigma > 0:
                    m = cv2.GaussianBlur(m, (0, 0), self.sigma * H / self.size[1])
                maps.append(m.astype(np.float32))
        return AnomalyOutput(np.array(scores), maps)
