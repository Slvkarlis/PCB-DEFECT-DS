#!/usr/bin/env bash
# Nuit 3 : correction de la fusion (D016) + adaptation à une nouvelle station (D015). Relançable :
# chaque entraînement déjà fait est sauté (train.py), chaque évaluation déjà écrite aussi.
cd "/c/Users/user/Desktop/pcb-detection"
PY="./.venv/Scripts/python.exe -I"
C=configs/experiments
ex() { ls -d results/experiments/$1_* 2>/dev/null | head -1; }
ev_pcb() {  # PCB-Defect, 161 images des layouts de test, stratégie calibrée
  [ -f "$(ex $1)/eval/pcbdefect_headline_mr0.8_test_images.csv" ] || $PY scripts/p1_10_test_pcbdefect.py --exp $1 --strategies calibrated --subset test_images
}
ev_old() {  # test d'origine (oubli ?)
  [ -f "$(ex $1)/eval/test_tiled_mr0.8_dspcbsd-pku-deeppcb_headline.csv" ] || $PY scripts/p1_05_evaluate.py --exp $1 --split test
}
ev_val() {
  [ -f "$(ex $1)/eval/val_tiled_mr0.8_dspcbsd-pku-deeppcb_headline.csv" ] || $PY scripts/p1_05_evaluate.py --exp $1 --split val
}
echo "[NUIT3 début] $(date)"
# 1) point zéro (E004, nouvelle fusion)
ev_pcb E004; ev_old E004; ev_val E004
# 2) courbe d'apprentissage, graine 42
$PY scripts/train.py $C/E032_*.yaml $C/E030_*.yaml $C/E033_*.yaml $C/E031_*.yaml
for e in E032 E030 E033 E031; do ev_pcb $e; ev_old $e; done
# 3) variance (graines 43, 44)
$PY scripts/train.py $C/E034_*.yaml $C/E035_*.yaml $C/E036_*.yaml $C/E037_*.yaml
for e in E034 E035 E036 E037; do ev_pcb $e; ev_old $e; done
# 4) base robuste (augmentations photométriques) puis adaptation depuis elle
$PY scripts/train.py $C/E012_*.yaml
ev_pcb E012; ev_old E012; ev_val E012
$PY scripts/train.py $C/E038_*.yaml $C/E039_*.yaml
for e in E038 E039; do ev_pcb $e; ev_old $e; done
# 5) YOLO26s + tous les négatifs
$PY scripts/train.py $C/E013_*.yaml
ev_val E013; ev_old E013; ev_pcb E013
# 6) réévaluation de toutes les ablations et du LOSO avec la nouvelle fusion
for e in E001 E002 E003 E005 E006 E007 E008 E009 E010 E011; do ev_val $e; done
[ -f "$(ex E020)/eval/test_tiled_mr0.8_dspcbsd_headline.csv" ] || $PY scripts/p1_05_evaluate.py --exp E020 --split test --sources dspcbsd
[ -f "$(ex E021)/eval/test_tiled_mr0.8_pku_headline.csv" ] || $PY scripts/p1_05_evaluate.py --exp E021 --split test --sources pku
[ -f "$(ex E022)/eval/test_tiled_mr0.8_deeppcb_headline.csv" ] || $PY scripts/p1_05_evaluate.py --exp E022 --split test --sources deeppcb
# 7) test final pré-enregistré D010 refait avec la nouvelle fusion (230 images, toutes stratégies)
[ -f "$(ex E004)/eval/pcbdefect_headline_mr0.8.csv" ] || $PY scripts/p1_10_test_pcbdefect.py --exp E004 --strategies native,auto,calibrated,multi,oracle
echo "[NUIT3 FINIE] $(date)"
