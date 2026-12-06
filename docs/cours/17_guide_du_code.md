# Chapitre 17 — Guide du code : chaque fichier, son rôle, son enchaînement

> Ce chapitre se lit en parallèle des autres. Pour chaque fichier, il dit **ce qu'il fait**, **qui l'appelle** et **ce qu'il produit**. Le principe d'organisation est simple : la logique réutilisable est dans le **paquet** `src/pcbdet/`, et chaque **étape** du projet est un **script** de `scripts/` qui appelle ce paquet. Les réglages vivent dans `configs/`, les sorties dans `data/`, `results/experiments/` et `results/`.

```
sources brutes (data/raw)
   │  p1_00_build_records.py  ── data/sources/*.py ──►  ImageRecord (data/records.py)
   ▼
enregistrements bruts (data/interim/records_raw_*.jsonl)
   │  p1_01_audit.py  ── data/audit.py, data/scale.py, data/leakage.py, viz/sheets.py
   ▼
enregistrements audités + rapport d'audit (results/audit)
   │  p1_02_taxonomy_sheets.py (vérification visuelle)    configs/taxonomy.yaml
   │  p1_03_prepare_dataset.py ── data/taxonomy.py, data/cleaning.py, data/splits.py,
   │                              data/tiling.py, data/export_yolo.py      configs/data_p1.yaml
   ▼
tuiles YOLO + listes (data/processed/p1_tiles_v1)
   │  train.py ── train/yolo_train.py, train/augment.py          configs/experiments/*.yaml
   ▼
modèles (results/experiments/<ID>/train/weights/best.pt)
   │  p1_05_evaluate.py ── infer/tiled.py, infer/backends.py, infer/merge.py, eval/runner.py, eval/detection.py
   │  p1_06_resolution_study.py, p1_07_error_analysis.py, p1_10_test_pcbdefect.py
   │  p1_08_export_onnx.py ── infer/thresholds.py     ──► models/final/pcb_detector.onnx
   ▼
démo : demo.py ── infer/autoscale.py + OnnxBackend (CPU)
```

---

## 1. `src/pcbdet/common/` — les outils de base
| Fichier | Rôle |
|---|---|
| `paths.py` | Trouve la racine du projet (le dossier qui contient `pyproject.toml`) et définit `RAW`, `INTERIM`, `PROCESSED`, `EXPERIMENTS`, `REPORTS`. Tous les chemins du projet passent par là : on peut déplacer le dossier. |
| `seed.py` | `set_seed(42)` fixe les graines aléatoires de Python, NumPy et PyTorch : un même script redonne le même résultat. |
| `io.py` | Lecture et écriture de JSON, JSONL (un objet par ligne) et YAML, en UTF-8. Convertit au passage les types NumPy. |
| `boxes.py` | Géométrie des boîtes : IoU, recouvrement, conversions entre (x1, y1, x2, y2) et le format YOLO normalisé. |

## 2. `src/pcbdet/data/` — des sources brutes au jeu d'entraînement
| Fichier | Rôle | Appelé par |
|---|---|---|
| `records.py` | Le **format commun** : `ImageRecord` (une image, ses boîtes, son groupe, son split, son échelle) et `Box`. Sauvegarde en JSONL. | partout |
| `sources/dspcbsd.py`, `pku.py`, `deeppcb.py`, `pcbdefect.py`, `visa.py` | Un **lecteur par source** qui traduit le format d'origine (COCO, XML VOC, TXT, masques) en `ImageRecord`. C'est la seule partie du code qui connaît les formats d'origine. | `p1_00_build_records.py`, `visa.load` |
| `audit.py` | Tables d'images et de boîtes (tailles, tranches COCO, taille en mm), **contrôles automatiques des labels** (dégénérées, doublons, conflits, énormes, allongées). | `p1_01_audit.py` |
| `scale.py` | Estimation de l'**échelle** : pas des pastilles (2,54 mm) par transformée de Hough, largeur des pistes par transformée de distance + squelette. | audit, `infer/autoscale.py` |
| `leakage.py` | **Hash perceptuel** (pHash), paires proches en distance de Hamming, regroupement (union-find). | audit, `splits.py` |
| `taxonomy.py` | Charge `configs/taxonomy.yaml` et remplace les classes d'origine par les classes unifiées. | préparation, évaluation |
| `cleaning.py` | Applique la **politique de nettoyage** : supprime, rogne ou signale. | `p1_03_prepare_dataset.py` |
| `splits.py` | **Découpages par groupe** (cartes, groupes, grappes de hash), stratifiés, et **contrôle de fuite**. | `p1_03_prepare_dataset.py` |
| `tiling.py` | **Mise à l'échelle + tuiles** de 640 px avec chevauchement ; fragments coupés peints en gris ; **collages** 2 × 2 pour les petites images. | préparation, inférence, Partie 2 |
| `export_yolo.py` | Écrit tuiles et labels au format YOLO, le **manifeste**, et les **listes** d'entraînement (ratios de négatifs, sources exclues). | préparation |

## 3. `src/pcbdet/train/` — entraîner
| Fichier | Rôle |
|---|---|
| `yolo_train.py` | Lit une config d'expérience, construit le modèle (poids pré-entraînés, architecture modifiée comme la tête P2), écrit `data.yaml`, copie la config et l'environnement (versions, GPU) dans le dossier de l'expérience, lance Ultralytics et résume le meilleur epoch. |
| `augment.py` | Le préréglage d'**augmentations photométriques** « pcb_photometric » (teinte du vernis, éclairage, flou, bruit, JPEG). |

## 4. `src/pcbdet/eval/` — mesurer
| Fichier | Rôle |
|---|---|
| `detection.py` | Le **cœur des métriques** : appariement glouton de type COCO, AP sur 101 points (identique à pycocotools), rappel et précision à un seuil, fausses alarmes par image, ventilations par classe, par taille et sans classe, niveau image. |
| `runner.py` | Fait tourner un prédicteur sur les **images originales** d'un split, **met en cache** les prédictions (JSONL), construit les entrées des métriques et produit les tableaux par source. |

## 5. `src/pcbdet/infer/` — prédire en production
| Fichier | Rôle |
|---|---|
| `tiled.py` | Le **prédicteur par tuiles** (type SAHI) : mise à l'échelle, découpage, détection par lots, retour aux coordonnées d'origine, fusion entre tuiles, multi-échelle. Contient aussi le prédicteur « image entière », la manière de la 1re tentative. |
| `backends.py` | Deux moteurs interchangeables : PyTorch (Ultralytics) et **ONNX Runtime** (CPU), avec décodage des sorties et NMS. |
| `merge.py` | La **fusion des doublons** entre tuiles : NMS ou NMM (fusion par union) avec l'intersection rapportée à la plus petite boîte. |
| `thresholds.py` | Les **seuils par classe** choisis pour un rappel visé sur la validation. |
| `autoscale.py` | L'**estimation automatique de l'échelle** d'une image inconnue, à partir de la largeur dominante des pistes. |

## 6. `src/pcbdet/anomaly/`, `reference/`, `pcba/` — Partie 2
| Fichier | Rôle |
|---|---|
| `anomaly/features.py` | Extracteurs de caractéristiques figés : WideResNet50 (couches 2 et 3, comme PatchCore) et DINOv2 (patchs d'un *vision transformer*). |
| `anomaly/patchcore.py` | Banque de mémoire, **coreset** glouton sur GPU, distance au plus proche voisin, cartes d'anomalie. |
| `anomaly/metrics.py` | I-AUROC, P-AUROC, **PRO**, et choix d'un seuil pour un taux de fausses alarmes ou un rappel. |
| `reference/registration.py` | **Recalage** : ORB + RANSAC pour l'alignement grossier, puis ECC pour l'affinage sous-pixel. |
| `reference/compare.py` | **Carte dorée** (médiane d'images normales recalées), dispersion normale, carte de différence normalisée, **contrôles par composant** (présent, décalé, tourné). |
| `pcba/supervised.py` | Segmentation **supervisée par tuiles** (YOLO-seg), qui produit une carte de probabilité au même format que les méthodes non supervisées. |

## 7. `scripts/` — une étape = un script
| Script | Étape | Produit |
|---|---|---|
| `p1_00_build_records.py` | lecture des sources | `data/interim/records_raw_*.jsonl` |
| `p1_01_audit.py` | 1. audit | `results/audit/*` |
| `p1_02_taxonomy_sheets.py` | 2. vérification visuelle | `results/audit/taxonomy/*.jpg` |
| `p1_03_prepare_dataset.py` | 2-3. nettoyage, découpage, tuiles | `data/processed/p1_tiles_v1/`, `records_final_*` |
| `p1_04_first_attempt_data.py` | données de E000 et E000b | `data/processed/p1_pku_fullimg/` |
| `train.py` | 4-5. entraînements (file) | `results/experiments/<ID>/` |
| `p1_05_evaluate.py` | évaluation ventilée | `results/experiments/<ID>/eval/*.csv` |
| `p1_06_resolution_study.py` | test de l'effondrement de résolution | `results/figures/p1_resolution_study.png` |
| `p1_07_error_analysis.py` | 6. faux négatifs et faux positifs | `results/experiments/<ID>/errors/*` |
| `p1_08_export_onnx.py` | 7. export + seuils + paquet | `models/final/*` |
| `p1_09_reference_bare.py` | référence sur cartes nues | `results/experiments/E050_reference_bare/` |
| `p1_10_test_pcbdefect.py` | 6. test final externe (`--subset test_images` pour les 16 dessins de test de l'adaptation) | `results/experiments/<ID>/eval/pcbdefect_*` |
| `p1_11_compare.py` | tableau des ablations (validation, fusion corrigée) | `results/partie1/ablations_val*.csv` |
| `p1_12_adapt_pcbdefect_data.py` | adaptation à une nouvelle station : découpage par dessin, tuiles, rejeu | `data/processed/p1_adapt_pcbdefect/` |
| `p1_13_merge_diagnostic.py` | diagnostic de la fusion des tuiles (prédictions brutes, chaque règle hors ligne) | `results/partie1/merge_diagnostic/` |
| `make_figures_p1_results.py`, `make_figure_adaptation.py` | figures de résultats du cours | `docs/cours/figures/fig20*`–`fig25*` |
| `nights/nuit*.sh` | files d'entraînement de nuit, relançables | `logs/nuit*.log` |
| `demo.py` | démonstration CPU | image annotée + JSON |
| `p2_10_anomaly.py` | 10. PatchCore / DINOv2 | `results/experiments/E100..E102/` |
| `p2_11_supervised_visa_data.py`, `p2_11_supervised_visa_eval.py` | 11. supervisé | `data/processed/p2_visa_seg/`, `results/experiments/E110/` |
| `p2_12_reference_visa.py` | 12. référence PCBA | `results/experiments/E120_reference_visa/` |
| `p2_13_fusion.py` | 13. système combiné | `results/partie2/fusion_*.csv` |
| `p2_14_leakage_check.py`, `p2_14b_solder_cls_test.py`, `p2_14c_spots_test_near_far.py` | contrôle des doublons E111/E112 et réévaluation | `results/partie2/leakage_solder.json`, `E111_test_near_far.csv`, `E112_test_dedup.csv` |
| `make_course_figures.py` | figures du cours | `docs/cours/figures/` |

## 8. `configs/` — tous les réglages hors du code
| Fichier | Contenu |
|---|---|
| `taxonomy.yaml` | les 11 classes, la correspondance par source, les classes annotées par source |
| `data_p1.yaml` | facteurs d'échelle par source, tuile, chevauchement, découpages, ratios de négatifs |
| `models/yolo11s-p2.yaml` | l'architecture YOLO11 avec tête P2 |
| `results/experiments/E0xx_*.yaml` | une expérience = modèle + données + hyperparamètres + augmentations + graine |

## 9. `tests/`
| Fichier | Vérifie |
|---|---|
| `test_tiling.py` | que les tuiles couvrent toute l'image, que les boîtes coupées sont gardées ou grisées, que les collages sont bien placés |
| `test_detection_metrics.py` | que notre AP est identique à celui de pycocotools |
| `test_anomaly_metrics.py` | PRO, P-AUROC et I-AUROC sur des cas connus |
