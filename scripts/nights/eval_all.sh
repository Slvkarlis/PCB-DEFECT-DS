#!/usr/bin/env bash
# Evaluations after training (GPU inference, ~1-2 h). Re-runnable: cached predictions are reused.
cd "/c/Users/user/Desktop/pcb-detection"
PY="./.venv/Scripts/python.exe -I"
set -x
# Part 2: supervised segmentation scored like the unsupervised methods (needed by the fusion)
[ -f results/experiments/E110_visa_seg_yolo11s/pcb4_outputs.npz ] || $PY scripts/p2_11_supervised_visa_eval.py
# Part 1: in-domain TEST (boards never seen), final model candidate E004 + baseline E001
$PY scripts/p1_05_evaluate.py --exp E004 --split test
$PY scripts/p1_05_evaluate.py --exp E001 --split test
# Part 1: leave-one-source-out, each model on the TEST split of the source it never saw
$PY scripts/p1_05_evaluate.py --exp E020 --split test --sources dspcbsd
$PY scripts/p1_05_evaluate.py --exp E021 --split test --sources pku
$PY scripts/p1_05_evaluate.py --exp E022 --split test --sources deeppcb
# Part 1: final external test PCB-Defect (unseen boards and acquisition): first attempt vs final
$PY scripts/p1_10_test_pcbdefect.py --exp E000 --strategies whole640,native,calibrated
$PY scripts/p1_10_test_pcbdefect.py --exp E004 --strategies whole640,native,auto,calibrated,multi,oracle
$PY scripts/p1_10_test_pcbdefect.py --exp E001 --strategies whole640,calibrated
# Part 1: error analysis + ONNX export / per-class thresholds of the final model
$PY scripts/p1_07_error_analysis.py --exp E004 --split val
$PY scripts/p1_08_export_onnx.py --exp E004
echo "[EVAL FINIE] $(date)"
