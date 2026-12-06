# Lancer les entraînements sur Google Colab

Tout le travail GPU restant est découpé en **7 notebooks**. Chacun tient dans une session Colab gratuite (GPU T4) et peut être relancé sans rien perdre.

## 1. Une seule fois : déposer les fichiers sur Google Drive
1. Dans **Mon Drive**, créez un dossier nommé exactement **`pcb-detection`**.
2. Déposez-y ces 3 fichiers du dossier `notebooks/colab/` :

| Fichier | Taille | Contenu |
|---|---|---|
| `pcb_code.zip` | 0,2 Mo | le code, les configurations, les annotations VisA |
| `data_p1_tiles.zip` | 975 Mo | les tuiles de la Partie 1 |
| `data_p2.zip` | 693 Mo | les données supervisées de la Partie 2 |

Ne les décompressez pas : les notebooks s'en chargent.

## 2. Pour chaque notebook
1. Sur https://colab.research.google.com, faites **Fichier → Importer un notebook** et choisissez le fichier `.ipynb`.
2. Choisissez **Exécution → Modifier le type d'exécution → GPU (T4)**.
3. Lancez **Exécution → Tout exécuter**. Autorisez l'accès à Google Drive quand Colab le demande.
4. Laissez l'onglet ouvert.

**Si Colab se déconnecte** (limite de temps, inactivité) : rouvrez le notebook et relancez **Tout exécuter**. Les expériences terminées sont sautées, et celle qui était en cours reprend à sa dernière époque, car tout est enregistré sur Drive au fur et à mesure.

| Notebook | Contenu | Durée estimée (T4) |
|---|---|---|
| `NB01_P1_baseline_et_graines` | baseline YOLO11s et 2 répétitions | ≈ 4 h |
| `NB02_P1_ablations_modele` | YOLO11n, YOLO26s, tête P2 | ≈ 4 h |
| `NB03_P1_ablations_donnees` | augmentations photométriques, 0 % ou tous les négatifs | ≈ 4 h |
| `NB04_P1_leave_one_source_out` | entraînement sans une des 3 sources | ≈ 3 h |
| `NB05_P1_gros_modeles` | YOLO11m et RT-DETR-l | ≈ 5 h |
| `NB06_P2_supervise` | segmentation VisA, joints de soudure, classification des joints | ≈ 3 h |
| `NB07_P2_anomalies` | PatchCore et DINOv2 sur VisA (à lancer **après NB06** si possible) | ≈ 1 h 30 |

Les notebooks sont indépendants et peuvent tourner dans n'importe quel ordre, un par session. NB01 est le plus important : lancez-le en premier.

Colab gratuit limite le temps de GPU par jour. Il est normal d'étaler l'ensemble sur plusieurs jours.

## 3. Ce qu'il faut me renvoyer
À la fin, chaque notebook crée sur votre Drive une archive **`pcb-detection/retours/NBxx_….zip`**. Elle contient les poids, les courbes et les résumés, et pèse de 20 à 150 Mo. Téléchargez-les et déposez-les dans le dossier **`notebooks/colab/retours/`** du projet sur votre PC, puis dites-moi lesquels sont arrivés. Je fais ensuite toute l'évaluation et l'analyse en local, sur le CPU, sans toucher à votre GPU.

Vous pouvez aussi me les envoyer au fur et à mesure : chaque notebook débloque une partie de l'analyse.
