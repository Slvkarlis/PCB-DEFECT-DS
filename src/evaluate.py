"""Évaluation des modèles, toujours sur les images originales complètes (pas sur les tuiles).

Chaque sous-commande appelle le script correspondant de scripts/ ; les options qui suivent sont
transmises telles quelles (voir `python scripts/<script> --help`). Les résultats sont écrits dans
results/experiments/<ID>_<nom>/eval/ et results/partie1|partie2/.

Exemples (depuis la racine du projet) :
    python src/evaluate.py detect --exp E013 --split test       # test interne, ventilé par source/classe/taille
    python src/evaluate.py external --exp E013                  # test final externe PCB-Defect
    python src/evaluate.py errors --exp E013 --split test       # faux négatifs / fausses alarmes
    python src/evaluate.py compare                              # tableau de comparaison des ablations
    python src/evaluate.py anomaly --method E101                # PatchCore / DINOv2 (Partie 2)
    python src/evaluate.py fusion --anomaly E101                # système combiné (Partie 2)
"""
from __future__ import annotations

import argparse

from pcbdet.common.scripts import run_script

COMMANDS = {
    "detect": ("p1_05_evaluate.py", "détecteur de la Partie 1 sur val/test (AP, rappel, fausses alarmes)"),
    "external": ("p1_10_test_pcbdefect.py", "test final externe sur PCB-Defect (cartes jamais vues)"),
    "errors": ("p1_07_error_analysis.py", "analyse des erreurs à partir des prédictions en cache"),
    "compare": ("p1_11_compare.py", "comparaison des expériences (ablations, choisies sur la validation)"),
    "resolution": ("p1_06_resolution_study.py", "étude de l'effet de la résolution de l'image"),
    "reference_bare": ("p1_09_reference_bare.py", "comparaison à une carte de référence (cartes nues)"),
    "anomaly": ("p2_10_anomaly.py", "détection d'anomalies non supervisée (I-AUROC, P-AUROC, PRO)"),
    "supervised": ("p2_11_supervised_visa_eval.py", "segmentation supervisée VisA, mêmes métriques"),
    "reference_pcba": ("p2_12_reference_visa.py", "comparaison à une carte de référence (PCBA)"),
    "fusion": ("p2_13_fusion.py", "fusion anomalies + supervisé + référence"),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog="\n".join(f"  {k:<15} {d}" for k, (_, d) in COMMANDS.items()))
    ap.add_argument("command", choices=sorted(COMMANDS), help="type d'évaluation")
    a, rest = ap.parse_known_args()
    run_script(COMMANDS[a.command][0], rest)


if __name__ == "__main__":
    main()
