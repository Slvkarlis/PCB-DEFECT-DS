# Détection de défauts sur circuits imprimés (PCB nus et cartes assemblées)

Projet de bout en bout :
- **Partie 1** : détecteur de défauts de PCB nus qui fonctionne quelle que soit la taille de l'image (tuiles + normalisation d'échelle), généralise à des cartes jamais vues, privilégie le rappel et tourne sur CPU (ONNX).
- **Partie 2** : cartes assemblées (PCBA) avec trois approches comparées puis combinées : détection supervisée, détection d'anomalies non supervisée (PatchCore, DINOv2) et comparaison à une carte de référence (recalage).

## Plateforme « PCB Intelligence » (branche `platform`)

Une couche d'application autour de ces modèles : interface web, API, historique, tableau de bord, rapports PDF / CSV,
identification de carte, vérification de BOM, assistant, détection de composants (C04), anomalies de cartes assemblées
(PatchCore, 4 produits VisA), mode haut rappel ; **expérimental** : comparaison au Gerber et lecture des marquages (OCR).
Le détecteur de défauts E013 est utilisé **sans modification**.

**Guide pas à pas pour tout refaire** (style TP) : `docs/guide/GUIDE_TP_PCB_Intelligence.pdf`
(source `docs/guide/GUIDE_TP.md`, régénéré par `scripts/make_guide_pdf.py`).

```bash
./.venv/Scripts/python.exe -m pip install -r requirements-platform.txt && ./.venv/Scripts/python.exe -m pip install -e . --no-deps
./.venv/Scripts/python.exe -I app/server.py        # http://127.0.0.1:8000
```
Tout est décrit (audit, architecture, décisions, résultats mesurés, limites, feuille de route) dans **`docs/PLATEFORME.md`**.

Documents à lire :
- `docs/cours_complet/COURS_PCB_Intelligence.pdf` : **le cours de tout le projet, avec des mots simples** (parties 1 et 2,
  plateforme, redressement, bilan), 49 pages ; source `docs/cours_complet/*.md`, régénéré par
  `scripts/make_guide_pdf.py --src docs/cours_complet --out docs/cours_complet/COURS_PCB_Intelligence.pdf --footer "Cours — PCB Intelligence"`.
- `cours/00_sommaire.md` : le cours technique des parties 1 et 2, chapitre par chapitre.
- `reports/rapport_partie1.md`, `reports/rapport_partie2.md` : les rapports de résultats.
- `JOURNAL.md` : toutes les décisions, expériences et problèmes, dans l'ordre chronologique.
- `PROGRESS.md` : l'état d'avancement, pour reprendre le travail.

## Installation (Windows, Python 3.12, GPU NVIDIA optionnel)

```bash
py -3.12 -m venv .venv
./.venv/Scripts/python.exe -m pip install --upgrade pip
./.venv/Scripts/python.exe -m pip install torch==2.12.0 torchvision==0.27.0 --index-url https://download.pytorch.org/whl/cu130
./.venv/Scripts/python.exe -m pip install -r requirements.txt
./.venv/Scripts/python.exe -m pip install -e .
```
Les versions exactes de tout l'environnement sont dans `requirements-lock.txt`. Sans GPU, installez la version CPU de torch : l'inférence ONNX ne nécessite pas de GPU.

## Structure

```
configs/                 taxonomie, définition du jeu de tuiles, architectures, une config YAML par expérience
src/pcbdet/
  common/                chemins, graines, entrées/sorties, géométrie des boîtes
  data/                  lecteurs des sources -> format commun, audit, taxonomie, nettoyage,
                         échelle, quasi-doublons, découpages, tuilage, export YOLO
  train/                 entraînement Ultralytics piloté par config, augmentations photométriques
  eval/                  métriques de détection (identiques à pycocotools) et ventilations
  infer/                 prédicteur par tuiles (type SAHI), fusion, seuils par classe, ONNX, échelle auto
  anomaly/               PatchCore, DINOv2-kNN, métriques I-AUROC / P-AUROC / PRO
  reference/             recalage (ORB + ECC), carte dorée, différence, contrôles de composants
  pcba/                  segmentation supervisée tuilée (Partie 2)
  viz/                   planches d'images
scripts/                 un script par étape, numérotés dans l'ordre d'exécution (p1_*, p2_*)
tests/                   tests unitaires (tuilage, métriques)
data/                    raw/ (sources), interim/ (enregistrements), processed/ (tuiles) — non versionné
experiments/<ID>_<nom>/  une expérience = config + entraînement + prédictions + évaluations
reports/                 audit, figures, rapports
cours/                   le cours (Markdown) et ses figures
```

## Enchaînement (Partie 1)

```bash
PY="./.venv/Scripts/python.exe -I"
$PY scripts/p1_00_build_records.py        # sources brutes -> enregistrements communs
$PY scripts/p1_01_audit.py                # audit : tailles, échelle, déséquilibre, labels, quasi-doublons
$PY scripts/p1_02_taxonomy_sheets.py      # planches de vérification de la taxonomie
$PY scripts/p1_03_prepare_dataset.py      # nettoyage, découpage par carte, tuiles, export YOLO
$PY scripts/p1_04_first_attempt_data.py   # données de la reproduction de la 1re tentative
$PY scripts/train.py configs/experiments/E001_baseline_yolo11s.yaml   # un ou plusieurs entraînements
$PY scripts/p1_05_evaluate.py --exp E001 --split val                   # évaluation ventilée
$PY scripts/p1_06_resolution_study.py     # test du diagnostic « effondrement de résolution »
$PY scripts/p1_07_error_analysis.py --exp E001 --split val            # faux négatifs / faux positifs
$PY scripts/p1_09_reference_bare.py       # comparaison à une référence sur cartes nues
$PY scripts/p1_10_test_pcbdefect.py --exp <final>                     # test final externe
$PY scripts/demo.py chemin/vers/carte.jpg  # démonstration CPU (ONNX) sur n'importe quelle image
```

## Enchaînement (Partie 2)

```bash
$PY scripts/p2_10_anomaly.py --method E100     # PatchCore 256 px (E101 : 512 px, E102 : DINOv2)
$PY scripts/p2_11_supervised_visa_data.py && $PY scripts/train.py configs/experiments/E110_visa_seg_yolo11s.yaml
$PY scripts/p2_11_supervised_visa_eval.py
$PY scripts/p2_12_reference_visa.py
$PY scripts/p2_13_fusion.py --anomaly E100
```

## Données
Les données ne sont pas incluses. Les sources, liens, licences et sommes de contrôle sont détaillés dans `PROGRESS.md` (section Données) et `JOURNAL.md` (O001). PCB-Defect sert **uniquement** au test final.

## Reproductibilité
Graine 42 partout (variance mesurée avec 43 et 44). Chaque expérience copie sa config, ses versions logicielles et son GPU dans `experiments/<ID>/`. Toutes les évaluations se font avec le même code, sur les images originales complètes.
