#!/usr/bin/env bash
# Nuit 2 (~11 h) : généralisation (LOSO), Partie 2, gros modèles. Relançable.
cd "/c/Users/user/Desktop/pcb-detection"
PY="./.venv/Scripts/python.exe -I"
$PY scripts/train.py configs/experiments/E020_loso_wo_dspcbsd.yaml configs/experiments/E021_loso_wo_pku.yaml \
  configs/experiments/E022_loso_wo_deeppcb.yaml configs/experiments/E110_visa_seg_yolo11s.yaml \
  configs/experiments/E111_spots_yolo11s.yaml configs/experiments/E112_solder_cls_yolo11s.yaml
[ -f results/experiments/E100_patchcore_wrn50_256/pcb4_outputs.npz ] || $PY scripts/p2_10_anomaly.py --method E100 --cats pcb4
[ -f results/experiments/E102_dinov2s_knn_448/pcb4_outputs.npz ] || $PY scripts/p2_10_anomaly.py --method E102
$PY scripts/train.py configs/experiments/E011_baseline_seed44.yaml configs/experiments/E009_rtdetr_l.yaml configs/experiments/E003_size_yolo11m.yaml
[ -f results/experiments/E101_patchcore_wrn50_512/pcb4_outputs.npz ] || $PY scripts/p2_10_anomaly.py --method E101
echo "[NUIT2 FINIE] $(date)"
