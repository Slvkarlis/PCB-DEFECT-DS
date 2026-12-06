# Détection de défauts sur circuits imprimés par vision par ordinateur (PCB nus et cartes assemblées)

## 1. Contexte et problématique

Un circuit imprimé (PCB) peut sortir de fabrication avec des défauts : piste coupée, court-circuit, morsure, éperon,
cuivre en trop, trou manquant… Sur une carte assemblée (PCBA), s'y ajoutent les composants manquants, déplacés, abîmés
et les défauts de soudure. Le contrôle visuel humain est lent et fatigant ; les machines d'inspection optique (AOI)
classiques reposent sur des règles et une carte de référence, et déclenchent beaucoup de fausses alarmes.

Une première tentative (YOLO11n entraîné sur des photos entières d'un seul jeu) donnait des résultats limités.
Cinq problèmes ont été identifiés et servent de fil conducteur au projet :

1. **la taille de l'image change les détections** : réduire une photo de 3 000 px à 640 px fait rétrécir les défauts ;
2. **qualité des données** : défauts collés numériquement, doublons, découpages qui laissent fuiter les cartes du test ;
3. **pas de généralisation** : le modèle ne marche que sur le type de carte vu à l'entraînement ;
4. **défauts manqués** (faux négatifs), surtout les plus petits ;
5. **fausses alarmes** sur des cartes saines.

**Problématique :** comment construire un détecteur de défauts qui fonctionne quelle que soit la taille de l'image,
qui généralise à des cartes jamais vues, qui privilégie le rappel (ne pas laisser passer un défaut) tout en gardant
peu de fausses alarmes, et qui tourne sur un simple CPU ?

## 2. Objectifs

- **Partie 1 : PCB nus.** Détecter et localiser 11 classes de défauts sur des images de toute taille, sur CPU (ONNX).
- **Partie 2 : cartes assemblées (PCBA).** Comparer trois approches (supervisée, détection d'anomalies, comparaison à une
  carte de référence) avec un protocole commun, puis les combiner.
- Mesurer honnêtement : découpage par carte sans fuite, évaluation sur les images originales complètes,
  test externe sur une station jamais vue (PCB-Defect).
- Documenter chaque décision (`docs/JOURNAL.md`) et expliquer le projet depuis zéro (`docs/cours/`).

## 3. Solution envisagée

**Partie 1 (détecteur de défauts de PCB nus)**

```
image (toute taille) ─► normalisation d'échelle ─► tuiles 640 px ─► YOLO26s ─► fusion des tuiles ─► seuils par classe ─► défauts
                         (pistes ≈ 12 px)           (20 % recouvr.)  (ONNX, CPU)  (boîtes en double)   (90 % de rappel)
```

1. **Normalisation d'échelle** : l'image est redimensionnée pour que les pistes fassent environ 12 px de large,
   donc que les défauts aient toujours à peu près la même taille apparente. Pour une nouvelle station, le facteur est
   calibré une fois à partir de la largeur des pistes.
2. **Tuiles de 640 px** avec 20 % de recouvrement, au lieu de réduire l'image : aucun défaut ne rétrécit.
3. **Détecteur YOLO26s** entraîné sur trois sources, avec toutes les cartes saines disponibles comme exemples négatifs.
4. **Fusion des tuiles** : un défaut vu par deux tuiles voisines n'est compté qu'une fois.
5. **Seuils par classe** orientés rappel, puis **export ONNX** pour une inférence sur CPU.
6. **Adaptation à une nouvelle station** : un réentraînement court avec 10 à 50 images annotées.

**Partie 2 (cartes assemblées)** : trois approches mesurées sur le même protocole (VisA, pcb1 à pcb4), puis combinées :
détection d'anomalies non supervisée (PatchCore, qui n'a besoin que de cartes normales), segmentation supervisée
(YOLO-seg, qui a besoin de défauts annotés) et comparaison à une carte de référence (recalage puis différence).

## 4. Approches et architectures

| Famille | Architectures | Rôle dans le projet |
|---|---|---|
| CNN de détection en une passe | **YOLO11** n / s / m, **YOLO26s** (Ultralytics) | détecteur principal ; comparaison de taille et de génération |
| Têtes multi-échelles (FPN) | YOLO11s **+ tête P2** (stride 4) | essai pour les très petits défauts |
| Transformeur de détection | **RT-DETR-l** | alternative au CNN, candidat « haut rappel » |
| Segmentation d'instances (famille U-Net / encodeur-décodeur) | **YOLO11s-seg** | défauts de cartes assemblées au pixel près (Partie 2) |
| Classification CNN | **YOLO11s-cls** | classification des joints de soudure (Partie 2) |
| Anomalies avec CNN pré-entraîné | **PatchCore** sur **WideResNet-50** (famille ResNet) | apprend seulement des cartes normales |
| Anomalies avec Vision Transformer | **DINOv2 ViT-S/14** + k plus proches voisins | même idée avec des caractéristiques ViT |
| Vision classique | recalage **ORB + ECC**, différence avec une carte dorée | comparaison à une référence |

Toutes les expériences (E000 à E120) et leur objet sont listées dans [`results/README.md`](results/README.md).

## 5. Données

| Jeu | Contenu | Rôle | Lien |
|---|---|---|---|
| DsPCBSD+ | 10 259 images, 20 276 défauts, 9 classes | entraînement principal | [Figshare](https://doi.org/10.6084/m9.figshare.24970329) |
| PKU-Market-PCB | 693 photos de 10 cartes, 6 classes | entraînement complémentaire | [PKU](https://robotics.pkusz.edu.cn/resources/datasetENG) |
| DeepPCB | 1 500 paires modèle / test, 6 classes | entraînement + paires de référence | [GitHub](https://github.com/tangsanli5201/DeepPCB) |
| PCB-Defect | 230 scans haute résolution, 6 classes | **test final externe uniquement** | [Mendeley](https://data.mendeley.com/datasets/vdj74sngvn) |
| VisA (pcb1 à pcb4) | cartes assemblées, masques au pixel | Partie 2 | [GitHub](https://github.com/amazon-science/spot-diff) |
| spotsDatasets, solder-joint-dataset | joints de soudure | Partie 2 | [1](https://github.com/hugh-98/spotsDatasets), [2](https://github.com/furkanulger/solder-joint-dataset) |

Les classes des quatre jeux de cartes nues sont unifiées en **11 classes** (`configs/taxonomy.yaml`).
Les images ne sont pas versionnées : téléchargement, licences et arborescence attendue dans [`data/README.md`](data/README.md).
L'analyse exploratoire est dans [`notebooks/exploratory_analysis.ipynb`](notebooks/exploratory_analysis.ipynb).

## 6. Principales étapes de réalisation

| # | Étape | Code | Sortie |
|---|---|---|---|
| 1 | Lecture des sources et format commun | `src/data_preprocessing.py --steps records` | `data/interim/` |
| 2 | Audit : tailles, échelle, classes, labels suspects, quasi-doublons | `--steps audit` · `notebooks/exploratory_analysis.ipynb` | `results/audit/` |
| 3 | Taxonomie unifiée et nettoyage | `--steps taxonomy` | `configs/taxonomy.yaml` |
| 4 | Normalisation d'échelle, découpage par carte, tuiles 640 px | `--steps prepare` | `data/processed/` |
| 5 | Reproduction de la 1re tentative, puis baseline YOLO11s | `src/train.py E000 E001` | `results/experiments/` |
| 6 | Ablations : taille, architecture, tête P2, augmentations, négatifs, RT-DETR | `src/train.py E002 … E013` | `results/partie1/` |
| 7 | Généralisation : leave-one-source-out, test externe, adaptation | `src/train.py E020 … E039` · `src/evaluate.py external` | `results/rapport_partie1.md` |
| 8 | Inférence : fusion des tuiles, seuils par classe, export ONNX, démo | `src/model.py` | `models/final/` |
| 9 | Partie 2 : anomalies, supervisé, référence, fusion | `src/evaluate.py anomaly / supervised / fusion` | `results/rapport_partie2.md` |

**Résultats principaux** (détails dans [`results/`](results/README.md)) :
- Partie 1, cartes jamais vues des sources d'entraînement : **85 %** des défauts trouvés avec une bonne boîte,
  **0,29** fausse alarme par image. Station inconnue : 2 % sans adaptation, 71 % avec 10 images annotées, 84 % avec 53.
- Partie 2, VisA : PatchCore + supervisé trouve **95,4 %** des anomalies avec **7,5 %** de cartes normales en alarme (I-AUROC 0,997).

## 7. Membres du groupe

| Nom | Prénom |
|---|---|
| _À compléter_ | _À compléter_ |
| _À compléter_ | _À compléter_ |

## 8. Technologies et bibliothèques

- **Langage :** Python 3.12
- **Apprentissage profond :** PyTorch 2.12, torchvision, Ultralytics 8.4 (YOLO11, YOLO26, RT-DETR), timm (WideResNet-50, DINOv2)
- **Inférence :** ONNX, ONNX Runtime (CPU), onnxslim, SAHI (inférence par tuiles, comparaison)
- **Images :** OpenCV, scikit-image, Pillow, albumentations, ImageHash (quasi-doublons)
- **Données et métriques :** NumPy, pandas, SciPy, scikit-learn, pycocotools
- **Visualisation :** Matplotlib, seaborn
- **Tests :** pytest
- **Entraînement :** GPU local NVIDIA RTX 4060 Ti 8 Go, ou Google Colab (notebooks dans `notebooks/colab/`)

Versions exactes : `requirements.txt` (bibliothèques) et `requirements-lock.txt` (environnement complet).

## 9. Installation et exécution

### Installation

```bash
git clone https://github.com/Slvkarlis/PCB-DEFECT-DS.git
cd PCB-DEFECT-DS
python -m venv .venv
# Windows : .venv\Scripts\activate      Linux / macOS : source .venv/bin/activate
pip install --upgrade pip
# PyTorch : version GPU (CUDA 13.0) ; sans GPU, installez la version CPU (l'inférence ONNX n'a pas besoin de GPU)
pip install torch==2.12.0 torchvision==0.27.0 --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
pip install -e .          # installe le paquet pcbdet (src/pcbdet)
pytest                    # tests unitaires : tuilage, fusion, métriques
```

### Exécution

Toutes les commandes se lancent depuis la racine du projet.

```bash
# 0. Démonstration immédiate avec le modèle fourni (CPU, aucune donnée à télécharger)
python src/model.py --predict chemin/vers/carte.jpg              # échelle estimée automatiquement
python src/model.py --predict carte.jpg --scale 0.5               # facteur d'échelle connu

# 1. Données (après téléchargement dans data/raw/, voir data/README.md)
python src/data_preprocessing.py                                  # Partie 1
python src/data_preprocessing.py --part 2                         # Partie 2

# 2. Entraînement (une config YAML par expérience dans configs/experiments/)
python src/train.py --list
python src/train.py E013                                          # modèle final de la Partie 1

# 3. Évaluation sur les images originales complètes
python src/evaluate.py detect --exp E013 --split test             # test interne
python src/evaluate.py external --exp E013                        # test externe PCB-Defect
python src/evaluate.py anomaly --method E101                      # Partie 2 : PatchCore 512 px
python src/evaluate.py fusion --anomaly E101                      # Partie 2 : système combiné

# 4. Export ONNX
python scripts/p1_08_export_onnx.py --exp E013
```

Chaque commande de `src/` appelle les scripts numérotés de `scripts/` (`p1_*`, `p2_*`), qui peuvent aussi être lancés
directement ; `scripts/run_all.sh` enchaîne tout le projet.

## 10. Organisation du dépôt

```
PCB-DEFECT-DS/
│
├── README.md
├── requirements.txt              bibliothèques (versions figées)
├── requirements-lock.txt         environnement complet
├── pyproject.toml                paquet pcbdet (pip install -e .)
├── .gitignore
│
├── data/
│   └── README.md                 sources, liens, licences, arborescence raw/ interim/ processed/
│
├── notebooks/
│   ├── exploratory_analysis.ipynb   analyse exploratoire des données
│   └── colab/                       notebooks d'entraînement sur Google Colab (NB00 à NB07)
│
├── src/
│   ├── data_preprocessing.py     préparation des données (lecture, audit, taxonomie, échelle, tuiles)
│   ├── model.py                  construction des modèles, chargement du détecteur final
│   ├── train.py                  entraînement piloté par config
│   ├── evaluate.py               évaluations (Partie 1 et Partie 2)
│   └── pcbdet/                   bibliothèque du projet
│       ├── common/               chemins, graines, entrées/sorties, géométrie des boîtes
│       ├── data/                 lecteurs des sources, taxonomie, échelle, tuilage, export YOLO
│       ├── train/                entraînement Ultralytics, augmentations
│       ├── eval/                 métriques de détection (identiques à pycocotools) et ventilations
│       ├── infer/                prédicteur par tuiles, fusion, seuils, ONNX, échelle automatique
│       ├── anomaly/              PatchCore, DINOv2-kNN, métriques I-AUROC / P-AUROC / PRO
│       ├── reference/            recalage ORB + ECC, carte dorée, différence
│       ├── pcba/                 segmentation supervisée tuilée (Partie 2)
│       └── viz/                  planches d'images
│
├── configs/                      taxonomie, architectures, une config YAML par expérience
├── scripts/                      un script par étape, numérotés dans l'ordre (p1_*, p2_*), démo
├── tests/                        tests unitaires
│
├── models/
│   ├── README.md
│   └── final/                    détecteur final ONNX + classes + seuils par classe
│
├── results/
│   ├── README.md                 résultats clés et index des expériences
│   ├── rapport_partie1.md, rapport_partie2.md
│   ├── audit/, figures/, partie1/, partie2/, demo/
│   └── experiments/<ID>_<nom>/   config, entraînement, évaluations, erreurs de chaque expérience
│
└── docs/
    ├── references.md             articles et jeux de données cités
    ├── JOURNAL.md                décisions, observations et expériences, dans l'ordre
    ├── PROGRESS.md               état d'avancement
    └── cours/                    cours complet en français (chapitres 00 à 17)
```

## Reproductibilité

Graine 42 partout (variance mesurée avec 43 et 44). Chaque expérience copie sa config, ses versions logicielles et son
GPU dans `results/experiments/<ID>/`. Toutes les évaluations utilisent le même code, sur les images originales complètes.
