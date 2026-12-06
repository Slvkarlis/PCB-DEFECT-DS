# Résultats

Tout ce que produisent l'audit, les entraînements et les évaluations. Les chiffres cités dans le README
principal et dans les rapports viennent de ces fichiers.

## À lire en premier

| Fichier | Contenu |
|---|---|
| [`rapport_partie1.md`](rapport_partie1.md) | Partie 1, PCB nus : diagnostic des 5 problèmes de départ, pipeline, résultats par source, classe et taille, test externe, adaptation |
| [`rapport_partie2.md`](rapport_partie2.md) | Partie 2, cartes assemblées : anomalies vs supervisé vs référence, puis système combiné |

## Résultats clés

**Partie 1 : modèle final E013 (YOLO26s), test interne sur cartes jamais vues**
- 85 % des défauts trouvés avec une bonne boîte (IoU ≥ 0,5), 90 % à peu près au bon endroit (IoU ≥ 0,1) ;
- 0,29 fausse alarme par image, 6 % de cartes saines en alarme ;
- station inconnue (PCB-Defect) : 2 % des défauts trouvés sans adaptation, 71 % avec 10 images annotées, 84 % avec 53.

**Partie 2 : VisA pcb1 à pcb4, moitié B du test (jamais utilisée pour les réglages)**

| Méthode | I-AUROC | Anomalies trouvées | Cartes normales en alarme |
|---|---|---|---|
| PatchCore 512 px (E101) | 0,987 | 88,8 % | 4,5 % |
| YOLO11s-seg supervisé (E110) | 0,984 | 97,4 % | 15,5 % |
| Carte de référence (E120) | 0,796 | 94,5 % | 69 % |
| **PatchCore + supervisé** | **0,997** | **95,4 %** | **7,5 %** |

## Arborescence

```
results/
├── rapport_partie1.md, rapport_partie2.md
├── audit/                 audit des données : tailles, échelle, classes, labels suspects, quasi-doublons,
│                          découpages (split_*.csv), fuites (leakage.json), planches de taxonomie
├── figures/               figures générales (étude de résolution, exemples VisA)
├── partie1/               tableaux de comparaison (ablations, graines, adaptation), diagnostic de fusion, figures
├── partie2/               fusion des méthodes, contrôles de doublons, audit PCBA
├── demo/                  sorties de la démo ONNX (image annotée + JSON des détections)
├── resolution_study*.json étude « effondrement de résolution » (nouvelle et ancienne fusion des tuiles)
└── experiments/<ID>_<nom>/
    ├── config.yaml        copie de la config d'entraînement
    ├── env.json           versions logicielles, GPU
    ├── train/             sorties Ultralytics (courbes, results.csv ; poids non versionnés)
    ├── train_summary.json meilleure époque et métriques de validation
    ├── eval/              évaluations sur les images complètes (CSV ventilés + ligne de synthèse *_headline.csv)
    └── errors/            analyse des faux négatifs / fausses alarmes
```

## Index des expériences

| ID | Partie | Objet |
|---|---|---|
| E000, E000b | 1 | reproduction de la 1re tentative (YOLO11n sur photos entières), puis même modèle sur tuiles |
| E001, E010, E011 | 1 | baseline YOLO11s sur tuiles normalisées, graines 42 / 43 / 44 |
| E002, E003 | 1 | taille du modèle : YOLO11n, YOLO11m |
| E004 | 1 | architecture YOLO26s |
| E005 | 1 | YOLO11s + tête P2 (petits objets) |
| E006, E012 | 1 | augmentations photométriques fortes (YOLO11s, YOLO26s) |
| E007, E008, **E013** | 1 | proportion de cartes saines : 0 %, toutes (YOLO11s), toutes (YOLO26s, **modèle final**) |
| E009 | 1 | RT-DETR-l (transformeur) |
| E020 à E022 | 1 | leave-one-source-out (généralisation à une source jamais vue) |
| E030 à E039 | 1 | adaptation à PCB-Defect avec 5 à 53 images annotées |
| E050 | 1 | comparaison à une carte de référence sur cartes nues (DeepPCB) |
| E100, E101, E102 | 2 | anomalies : PatchCore 256 px, PatchCore 512 px, DINOv2-kNN 448 px |
| E110 | 2 | segmentation supervisée YOLO11s-seg sur VisA |
| E111, E112 | 2 | joints de soudure : localisation (YOLO11s), classification (YOLO11s-cls) |
| E120 | 2 | comparaison à une carte de référence sur VisA |

Le raisonnement derrière chaque expérience (hypothèse, résultat, décision) est dans `docs/JOURNAL.md`.
Les résultats sont régénérés avec `python src/evaluate.py ...` (voir le README principal).
