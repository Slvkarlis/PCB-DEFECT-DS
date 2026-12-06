"""Entraînement d'une ou plusieurs expériences décrites par des configs YAML (configs/experiments/).

Chaque expérience est écrite dans results/experiments/<ID>_<nom>/ : copie de la config, versions
logicielles, GPU, poids, courbes et train_summary.json. Une expérience déjà terminée est sautée et une
expérience interrompue reprend à sa dernière époque. Le code est dans pcbdet.train et scripts/train.py.

Exemples (depuis la racine du projet) :
    python src/train.py E001                         # par identifiant
    python src/train.py E001 E013 E110               # file d'attente
    python src/train.py configs/experiments/E004_arch_yolo26s.yaml
    python src/train.py --list                       # expériences disponibles
"""
from __future__ import annotations

import argparse

from pcbdet.common.paths import CONFIGS
from pcbdet.common.scripts import run_script

EXP_CONFIGS = CONFIGS / "experiments"


def resolve(exp: str) -> str:
    """Identifiant (E001) ou chemin vers une config YAML -> chemin de la config."""
    if exp.endswith((".yaml", ".yml")):
        return exp
    found = sorted(EXP_CONFIGS.glob(f"{exp}_*.yaml"))
    if not found:
        raise SystemExit(f"aucune config pour {exp} dans {EXP_CONFIGS}")
    return str(found[0])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiments", nargs="*", help="identifiants (E001) ou chemins de configs YAML")
    ap.add_argument("--resume", action="store_true", help="force la reprise depuis last.pt")
    ap.add_argument("--list", action="store_true", help="liste les configs d'expériences et quitte")
    a = ap.parse_args()
    if a.list or not a.experiments:
        for p in sorted(EXP_CONFIGS.glob("*.yaml")):
            print(p.stem)
        return
    run_script("train.py", [resolve(e) for e in a.experiments] + (["--resume"] if a.resume else []))


if __name__ == "__main__":
    main()
