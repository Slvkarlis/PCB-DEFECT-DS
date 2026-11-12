#!/usr/bin/env bash
# Nuit 1 (~11 h) : baseline, variance, ablations principales. Relançable (étapes faites sautées).
cd "/c/Users/user/Desktop/pcb-detection"
PY="./.venv/Scripts/python.exe -I"
$PY scripts/train.py configs/experiments/E001_baseline_yolo11s.yaml configs/experiments/E002_size_yolo11n.yaml \
  configs/experiments/E005_p2_yolo11s.yaml configs/experiments/E004_arch_yolo26s.yaml \
  configs/experiments/E006_photometric_yolo11s.yaml configs/experiments/E007_neg00_yolo11s.yaml \
  configs/experiments/E008_negall_yolo11s.yaml configs/experiments/E010_baseline_seed43.yaml
echo "[NUIT1 FINIE] $(date)"
