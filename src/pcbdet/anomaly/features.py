"""Patch feature extractors for anomaly detection (frozen, ImageNet / self-supervised weights).

WRN50 (PatchCore, Roth et al. CVPR 2022): layer2 (stride 8) + layer3 (stride 16, upsampled),
3x3 local average ("neighbourhood aggregation"), channel-wise adaptive pooling to `dim`.
DINOv2 ViT (AnomalyDINO-style, Damm et al. WACV 2025): L2-normalised patch tokens (stride 14).
"""
from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)


def to_tensor(imgs_bgr: list[np.ndarray], size: tuple[int, int]) -> torch.Tensor:
    """Resize (w,h)=size, BGR->RGB, ImageNet-normalise, NCHW float32."""
    arr = []
    for im in imgs_bgr:
        x = cv2.resize(im, size, interpolation=cv2.INTER_AREA)[:, :, ::-1].astype(np.float32) / 255.0
        arr.append((x - IMAGENET_MEAN) / IMAGENET_STD)
    return torch.from_numpy(np.stack(arr).transpose(0, 3, 1, 2).copy())


class WRN50Features(torch.nn.Module):
    def __init__(self, dim: int = 1024, device: str = "cuda"):
        super().__init__()
        import torchvision

        m = torchvision.models.wide_resnet50_2(weights=torchvision.models.Wide_ResNet50_2_Weights.IMAGENET1K_V1)
        self.stem = torch.nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool, m.layer1)
        self.layer2, self.layer3 = m.layer2, m.layer3
        self.dim = dim
        self.stride = 8
        self.eval().to(device)
        self.device = device

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: NCHW normalised -> (N, dim, H/8, W/8)."""
        x = x.to(self.device)
        f1 = self.layer2(self.stem(x))
        f2 = self.layer3(f1)
        f1 = F.avg_pool2d(f1, 3, 1, 1)
        f2 = F.avg_pool2d(f2, 3, 1, 1)
        f2 = F.interpolate(f2, size=f1.shape[-2:], mode="bilinear", align_corners=False)
        f = torch.cat([f1, f2], 1)  # (N, 1536, h, w)
        n, c, h, w = f.shape
        f = f.permute(0, 2, 3, 1).reshape(-1, 1, c)
        f = F.adaptive_avg_pool1d(f, self.dim).reshape(n, h, w, self.dim).permute(0, 3, 1, 2)
        return f


class DinoV2Features(torch.nn.Module):
    def __init__(self, name: str = "vit_small_patch14_dinov2.lvd142m", device: str = "cuda"):
        super().__init__()
        import timm

        self.model = timm.create_model(name, pretrained=True, num_classes=0, dynamic_img_size=True).eval().to(device)
        self.device = device
        self.stride = 14

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.device)
        tok = self.model.forward_features(x)  # (N, 1+reg+HW, C)
        n, _, H, W = x.shape
        h, w = H // 14, W // 14
        tok = tok[:, -h * w:, :]
        tok = F.normalize(tok, dim=-1)
        return tok.reshape(n, h, w, -1).permute(0, 3, 1, 2)
