"""Préparation des données : sources brutes -> enregistrements communs -> audit -> nettoyage -> tuiles YOLO.

Point d'entrée unique pour les étapes de données. Le code de chaque étape est dans scripts/
(p1_0x, p2_0x) et dans le paquet pcbdet (pcbdet.data, pcbdet.common).

Exemples (depuis la racine du projet) :
    python src/data_preprocessing.py                     # Partie 1, toutes les étapes
    python src/data_preprocessing.py --part 2            # Partie 2 (VisA, joints de soudure)
    python src/data_preprocessing.py --steps audit prepare
    python src/data_preprocessing.py --list              # affiche les étapes disponibles

Entrée  : data/raw/<source>/ (voir data/README.md pour le téléchargement)
Sorties : data/interim/ (enregistrements), data/processed/ (tuiles et listes), results/audit/ (audit)
"""
from __future__ import annotations

import argparse

from pcbdet.common.scripts import run_script

# (nom de l'étape, script, description) dans l'ordre d'exécution
STEPS = {
    1: [
        ("records", "p1_00_build_records.py", "lit chaque source et la convertit au format commun"),
        ("audit", "p1_01_audit.py", "tailles, échelle, déséquilibre, labels suspects, quasi-doublons"),
        ("taxonomy", "p1_02_taxonomy_sheets.py", "planches de vérification de la taxonomie unifiée (11 classes)"),
        ("prepare", "p1_03_prepare_dataset.py", "nettoyage, découpage par carte, normalisation d'échelle, tuiles 640 px"),
        ("first_attempt", "p1_04_first_attempt_data.py", "données de la reproduction de la 1re tentative (E000)"),
        ("adapt", "p1_12_adapt_pcbdefect_data.py", "jeux d'adaptation PCB-Defect (5 à 50 images annotées)"),
    ],
    2: [
        ("audit_pcba", "p2_09_audit_pcba.py", "audit des cartes assemblées VisA pcb1 à pcb4"),
        ("visa_seg", "p2_11_supervised_visa_data.py", "jeu de segmentation supervisée VisA (tuiles)"),
        ("solder", "p2_11b_solder_data.py", "jeux de localisation et de classification des joints de soudure"),
    ],
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", type=int, choices=[1, 2], default=1, help="partie du projet (1 = PCB nus, 2 = PCBA)")
    ap.add_argument("--steps", nargs="+", default=None, help="sous-ensemble d'étapes (par défaut : toutes)")
    ap.add_argument("--list", action="store_true", help="affiche les étapes et quitte")
    a = ap.parse_args()

    steps = STEPS[a.part]
    if a.list:
        for part, items in STEPS.items():
            print(f"Partie {part}")
            for name, script, desc in items:
                print(f"  {name:<14} scripts/{script:<32} {desc}")
        return
    known = {name for name, _, _ in steps}
    if a.steps:
        unknown = set(a.steps) - known
        if unknown:
            ap.error(f"étapes inconnues pour la partie {a.part} : {sorted(unknown)} (connues : {sorted(known)})")
        steps = [s for s in steps if s[0] in a.steps]
    for _, script, _ in steps:
        run_script(script)


if __name__ == "__main__":
    main()
