"""Modèles du projet : construction pour l'entraînement et chargement du détecteur final.

Architectures utilisées (une config YAML par expérience dans configs/experiments/) :
  - Partie 1, détection : YOLO11n/s/m, YOLO26s, YOLO11s avec tête P2, RT-DETR-l (Ultralytics).
    Modèle retenu : E013 = YOLO26s + toutes les cartes saines, exporté en ONNX (models/final/).
  - Partie 2, cartes assemblées : segmentation YOLO11s-seg (E110), détection des joints (E111),
    classification des joints (E112), anomalies PatchCore (WideResNet-50) et DINOv2-kNN,
    comparaison à une carte de référence (recalage ORB + ECC).

Le détecteur ne voit jamais l'image entière : elle est remise à l'échelle d'entraînement puis découpée
en tuiles de 640 px (20 % de recouvrement) ; les détections des tuiles sont fusionnées (pcbdet.infer).

Exemples :
    python src/model.py --info                    # description du modèle final
    python src/model.py --predict carte.jpg       # détection CPU (ONNX) sur une image de n'importe quelle taille
    python src/model.py --predict carte.jpg --scale 0.5
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from pcbdet.common.paths import ROOT

FINAL_ONNX = ROOT / "models" / "final" / "pcb_detector.onnx"


def build_training_model(model_cfg: dict):
    """Modèle Ultralytics décrit par la section `model:` d'une config d'expérience (YOLO ou RT-DETR)."""
    from pcbdet.train.yolo_train import build_model

    return build_model(model_cfg)


def load_final_detector(onnx_path: str | Path = FINAL_ONNX, conf: float = 0.01, threads: int | None = None):
    """Détecteur final prêt à l'emploi sur CPU.

    Renvoie (predictor, names, thresholds) : predictor(image_bgr, facteur_echelle) -> Detections,
    names = noms des 11 classes, thresholds = seuils par classe orientés rappel (90 % en validation).
    """
    from pcbdet.infer.backends import OnnxBackend
    from pcbdet.infer.tiled import TiledPredictor

    onnx_path = Path(onnx_path)
    meta = json.loads(onnx_path.with_suffix(".json").read_text(encoding="utf-8"))
    th_path = Path(str(onnx_path.with_suffix("")) + "_thresholds.json")
    thresholds = json.loads(th_path.read_text(encoding="utf-8")) if th_path.exists() else {}
    predictor = TiledPredictor(OnnxBackend(onnx_path, intra_threads=threads), conf=conf)
    return predictor, meta["names"], thresholds


def info(onnx_path: Path = FINAL_ONNX) -> dict:
    """Métadonnées du modèle final (classes, expérience d'origine, facteurs d'échelle, parité ONNX/PyTorch)."""
    return json.loads(onnx_path.with_suffix(".json").read_text(encoding="utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--info", action="store_true", help="affiche la description du modèle final")
    g.add_argument("--predict", metavar="IMAGE", help="lance la détection sur une image (scripts/demo.py)")
    a, rest = ap.parse_known_args()
    if a.info:
        print(json.dumps(info(), indent=1, ensure_ascii=False))
        return
    from pcbdet.common.scripts import run_script

    run_script("demo.py", [a.predict, *rest])  # options de demo.py acceptées : --scale, --conf, --out, ...


if __name__ == "__main__":
    main()
