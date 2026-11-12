"""pcbdet: PCB / PCBA defect inspection toolkit.

Sub-packages
------------
common     shared helpers (paths, seeding, I/O, box geometry)
data       dataset readers -> unified records, audit, taxonomy, cleaning, scale, splits, tiling, YOLO export
train      thin wrappers around Ultralytics training with saved configs
eval       our own detection metrics (per class / size / source breakdowns)
infer      tiled (SAHI-like) inference, merging, per-class thresholds, ONNX runtime backend
viz        drawing helpers and contact sheets
anomaly    unsupervised anomaly detection (PatchCore, DINOv2 kNN) + metrics (AUROC, PRO)
reference  golden-reference comparison (registration, difference, component checks)
pcba       combination of the three PCBA approaches
"""
__version__ = "0.1.0"
