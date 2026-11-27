"""Inference backends: they all take a list of HxWx3 BGR uint8 tiles of the SAME size (640x640)
and return, for each tile, (boxes xyxy in tile pixels, scores, class ids)."""
from __future__ import annotations

from pathlib import Path

import numpy as np


def _default_device():
    """PCBDET_DEVICE=cpu forces CPU inference (default: GPU 0 if available)."""
    import os

    import torch

    d = os.environ.get("PCBDET_DEVICE")
    return d if d else (0 if torch.cuda.is_available() else "cpu")


class UltralyticsBackend:
    """PyTorch backend through Ultralytics (YOLO or RT-DETR weights)."""

    def __init__(self, weights: str | Path, device: str | int | None = None, imgsz: int = 640, half: bool = True,
                 iou: float = 0.6, max_det: int = 300, batch: int = 16):
        from ultralytics import RTDETR, YOLO

        w = str(weights)
        self.model = RTDETR(w) if "rtdetr" in w.lower() else YOLO(w)
        self.device, self.imgsz, self.half, self.iou, self.max_det, self.batch = (device if device is not None else _default_device()), imgsz, half, iou, max_det, batch
        self.names = self.model.names

    def __call__(self, tiles: list[np.ndarray], conf: float = 0.001):
        out = []
        for i in range(0, len(tiles), self.batch):
            res = self.model.predict(tiles[i:i + self.batch], imgsz=self.imgsz, conf=conf, iou=self.iou,
                                     max_det=self.max_det, quantize=16 if self.half else 32, device=self.device, verbose=False)
            for r in res:
                b = r.boxes
                out.append((b.xyxy.cpu().numpy().astype(float), b.conf.cpu().numpy().astype(float),
                            b.cls.cpu().numpy().astype(int)))
        return out


def nms(boxes: np.ndarray, scores: np.ndarray, iou: float) -> np.ndarray:
    """IoU non-maximum suppression -> kept indices, by decreasing score.
    torchvision.ops.nms when torch is installed (same result as before), else a numpy version, so the
    CPU/ONNX path does not need PyTorch."""
    try:
        import torch
        import torchvision
        return torchvision.ops.nms(torch.from_numpy(boxes), torch.from_numpy(scores), iou).numpy()
    except ImportError:
        pass
    order = np.argsort(-scores, kind="stable")
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    keep = []
    while len(order):
        i = order[0]
        keep.append(i)
        rest = order[1:]
        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        o = inter / np.maximum(area[i] + area[rest] - inter, 1e-9)
        order = rest[o <= iou]
    return np.array(keep, int)


class OnnxBackend:
    """ONNX Runtime backend (CPU by default) for an Ultralytics export.

    Handles both output layouts:
      - classic YOLO head  (1, 4+nc, A): cx,cy,w,h + class scores per anchor -> we run NMS
      - end-to-end heads   (1, K, 6)   : x1,y1,x2,y2,score,class (YOLO26 / nms=True exports)
    """

    def __init__(self, onnx_path: str | Path, providers: list[str] | None = None, iou: float = 0.6,
                 max_det: int = 300, imgsz: int = 640, intra_threads: int | None = None):
        import onnxruntime as ort

        so = ort.SessionOptions()
        if intra_threads:
            so.intra_op_num_threads = intra_threads
        self.sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=providers or ["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0]
        self.batch_fixed = isinstance(self.inp.shape[0], int)
        self.iou, self.max_det, self.imgsz = iou, max_det, imgsz

    def _pre(self, tiles: list[np.ndarray]) -> np.ndarray:
        x = np.stack([t[:, :, ::-1] for t in tiles]).astype(np.float32) / 255.0  # BGR->RGB
        return np.ascontiguousarray(x.transpose(0, 3, 1, 2))

    def __call__(self, tiles: list[np.ndarray], conf: float = 0.001):
        out = []
        step = 1 if self.batch_fixed else 8
        for i in range(0, len(tiles), step):
            pred = self.sess.run(None, {self.inp.name: self._pre(tiles[i:i + step])})[0]
            for p in pred:
                if p.ndim == 2 and p.shape[-1] == 6:  # end-to-end (K, 6)
                    keep = p[:, 4] >= conf
                    p = p[keep]
                    out.append((p[:, :4].astype(float), p[:, 4].astype(float), p[:, 5].astype(int)))
                    continue
                p = p.T  # (A, 4+nc)
                cls_scores = p[:, 4:]
                c = cls_scores.argmax(1)
                s = cls_scores[np.arange(len(p)), c]
                keep = s >= conf
                p, c, s = p[keep], c[keep], s[keep]
                xy = np.stack([p[:, 0] - p[:, 2] / 2, p[:, 1] - p[:, 3] / 2, p[:, 0] + p[:, 2] / 2, p[:, 1] + p[:, 3] / 2], 1)
                if len(xy):
                    off = c[:, None] * 4096.0  # class-wise NMS via coordinate offset
                    k = nms((xy + off).astype(np.float32), s.astype(np.float32), self.iou)[: self.max_det]
                    xy, s, c = xy[k], s[k], c[k]
                out.append((xy.astype(float), s.astype(float), c.astype(int)))
        return out
