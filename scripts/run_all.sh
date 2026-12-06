#!/usr/bin/env bash
# Master runner: ONE GPU job at a time (no contention), every step skipped if already done.
# Re-launch safely after a crash/reboot:  nohup bash scripts/run_all.sh > logs/run_all.log 2>&1 &
cd "/c/Users/user/Desktop/pcb-detection"
PY="./.venv/Scripts/python.exe -I"
step() { echo "[step] $1 $(date +%H:%M)"; }

step "E001 baseline"
$PY scripts/train.py configs/experiments/E001_baseline_yolo11s.yaml

step "resolution study"
[ -f results/resolution_study.json ] || $PY scripts/p1_06_resolution_study.py > logs/p1_06_resolution.log 2>&1

step "E001 eval val"
$PY scripts/p1_11_compare.py --only E001 > logs/eval_E001.log 2>&1
$PY scripts/p1_07_error_analysis.py --exp E001 --split val > logs/errors_E001.log 2>&1

step "anomaly E100 pcb4"
[ -f results/experiments/E100_patchcore_wrn50_256/pcb4_outputs.npz ] || $PY scripts/p2_10_anomaly.py --method E100 --cats pcb4 > logs/p2_E100_pcb4.log 2>&1
step "anomaly E102"
[ -f results/experiments/E102_dinov2s_knn_448/pcb4_outputs.npz ] || $PY scripts/p2_10_anomaly.py --method E102 > logs/p2_E102.log 2>&1

step "training queue"
$PY scripts/train.py \
  configs/experiments/E110_visa_seg_yolo11s.yaml \
  configs/experiments/E002_size_yolo11n.yaml \
  configs/experiments/E004_arch_yolo26s.yaml \
  configs/experiments/E005_p2_yolo11s.yaml \
  configs/experiments/E006_photometric_yolo11s.yaml \
  configs/experiments/E007_neg00_yolo11s.yaml \
  configs/experiments/E008_negall_yolo11s.yaml \
  configs/experiments/E010_baseline_seed43.yaml \
  configs/experiments/E011_baseline_seed44.yaml \
  configs/experiments/E020_loso_wo_dspcbsd.yaml \
  configs/experiments/E021_loso_wo_pku.yaml \
  configs/experiments/E022_loso_wo_deeppcb.yaml \
  configs/experiments/E111_spots_yolo11s.yaml \
  configs/experiments/E112_solder_cls_yolo11s.yaml \
  configs/experiments/E003_size_yolo11m.yaml \
  configs/experiments/E009_rtdetr_l.yaml

step "E110 eval"
[ -f results/experiments/E110_visa_seg_yolo11s/summary_eval.json ] || $PY scripts/p2_11_supervised_visa_eval.py > logs/p2_E110_eval.log 2>&1
step "compare all"
$PY scripts/p1_11_compare.py > logs/compare_all.log 2>&1
step "anomaly E101 (512 px)"
[ -f results/experiments/E101_patchcore_wrn50_512/pcb4_outputs.npz ] || $PY scripts/p2_10_anomaly.py --method E101 > logs/p2_E101.log 2>&1
step "ALL DONE"
