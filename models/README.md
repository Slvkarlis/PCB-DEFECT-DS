# Modèles

## Modèle final (versionné) : `models/final/`

| Fichier | Contenu |
|---|---|
| `pcb_detector.onnx` | détecteur de défauts de PCB nus, **E013** (YOLO26s, tuiles 640 px, toutes les cartes saines comme négatifs), export ONNX pour CPU |
| `pcb_detector.json` | noms des 11 classes, expérience d'origine, facteurs d'échelle d'entraînement par source, parité ONNX / PyTorch |
| `pcb_detector_thresholds.json` | un seuil par classe : le plus haut qui garde 90 % de rappel en validation |

Parité vérifiée : AP50 (toutes classes confondues) = 0,8956 en ONNX comme en PyTorch.
Vitesse sur CPU (Ryzen 7 2700) : environ 0,1 s par tuile, soit 0,65 s pour une photo PKU de 3 000 px.

### Utilisation

```bash
python src/model.py --info                          # description du modèle
python src/model.py --predict carte.jpg             # échelle estimée automatiquement
python src/model.py --predict carte.jpg --scale 0.5 # facteur d'échelle connu
```

En Python :

```python
import cv2
from model import load_final_detector          # depuis src/ (ou pcbdet.infer après pip install -e .)
from pcbdet.infer.thresholds import apply_thresholds

predictor, names, thresholds = load_final_detector()
img = cv2.imread("carte.jpg")
det = predictor(img, 0.5)                        # 0.5 = facteur d'échelle de la station
det = det.filter(apply_thresholds(det.scores, det.classes, names, thresholds, default=0.25))
```

### Régénérer l'export

```bash
python scripts/p1_08_export_onnx.py --exp E013
```

## Poids d'entraînement (non versionnés)

Les poids PyTorch de chaque expérience (`best.pt`, `last.pt`) sont produits dans
`results/experiments/<ID>_<nom>/train/weights/`. Ils sont exclus de Git (`.gitignore`) à cause de leur taille.
Les poids pré-entraînés COCO / ImageNet (`yolo11s.pt`, `yolo26s.pt`, WideResNet-50, DINOv2 ViT-S/14) sont
téléchargés automatiquement par Ultralytics et timm au premier lancement.

## Architectures comparées

| Partie | Modèle | Expériences |
|---|---|---|
| 1 | YOLO11n / s / m | E002, E001, E003 |
| 1 | YOLO11s + tête P2 (stride 4) | E005 (`configs/models/yolo11s-p2.yaml`) |
| 1 | YOLO26s (sans NMS) | E004, E012, **E013** |
| 1 | RT-DETR-l (transformeur) | E009 |
| 2 | YOLO11s-seg (segmentation) | E110 |
| 2 | YOLO11s (joints) / YOLO11s-cls (classification) | E111, E112 |
| 2 | PatchCore (WideResNet-50), DINOv2-kNN | E100, E101, E102 |
| 1-2 | Comparaison à une carte de référence (ORB + ECC) | E050, E120 |
