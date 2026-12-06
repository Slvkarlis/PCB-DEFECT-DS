# Données

Les images ne sont **pas versionnées** (plusieurs Go, licences variées). Seul ce fichier l'est.
Téléchargez chaque source depuis son lien officiel et placez-la dans `data/raw/<dossier>/`.

## Sources

| Dossier `data/raw/` | Jeu de données | Contenu | Rôle dans le projet | Licence | Lien |
|---|---|---|---|---|---|
| `dspcbsd/` | DsPCBSD+ (Lv et al., 2024) | 10 259 recadrages de PCB nus, 20 276 défauts, 9 classes (YOLO + COCO) | entraînement principal (Partie 1) | CC BY 4.0 | [Figshare](https://doi.org/10.6084/m9.figshare.24970329) · [article](https://doi.org/10.1038/s41597-024-03656-8) |
| `pku/` | PKU-Market-PCB (Huang & Wei, 2019) | 693 photos de 10 cartes, 6 classes (VOC) ; dossier `rotation/` ignoré | entraînement complémentaire (Partie 1) | pas de licence explicite (recherche) | [site du laboratoire](https://robotics.pkusz.edu.cn/resources/datasetENG) · [article](https://arxiv.org/abs/1901.08204) |
| `deeppcb/` | DeepPCB (Tang et al., 2019) | 1 500 paires modèle / test binarisées 640×640, 6 classes | entraînement + paires de référence (Partie 1) | MIT | [GitHub](https://github.com/tangsanli5201/DeepPCB) |
| `pcbdefect/` | PCB-Defect (2025) | 230 scans haute résolution de cartes artisanales, 6 classes | **test final externe uniquement**, puis adaptation | CC BY 4.0 | [Mendeley Data](https://data.mendeley.com/datasets/vdj74sngvn) · [article](https://doi.org/10.1016/j.dib.2025.112296) |
| `visa/` | VisA (Zou et al., 2022), catégories pcb1 à pcb4 | cartes assemblées, masques d'anomalies au pixel | Partie 2 (anomalies, supervisé, référence) | CC BY 4.0 | [GitHub spot-diff](https://github.com/amazon-science/spot-diff) |
| `gh_hugh-98_spotsDatasets/` | spotsDatasets | images AOI de joints de soudure, boîtes VOC (classe « spot ») | Partie 2, localisation des joints | pas de licence explicite | [GitHub](https://github.com/hugh-98/spotsDatasets) |
| `gh_furkanulger_solder-joint-dataset/` | solder-joint-dataset | vignettes de joints, 5 classes | Partie 2, classification des joints | pas de licence explicite | [GitHub](https://github.com/furkanulger/solder-joint-dataset) |

> **PCB-Defect** ne sert jamais à l'entraînement ni au choix des réglages : c'est le juge final sur des cartes jamais vues.
> La version utilisée compte 230 images et 1 704 boîtes droites ; la version 2 du dépôt Mendeley ajoute des annotations orientées.

## Arborescence attendue

```
data/
├── README.md            (ce fichier, seul fichier versionné)
├── raw/                 sources téléchargées, telles quelles
│   ├── dspcbsd/
│   ├── pku/
│   ├── deeppcb/
│   ├── pcbdefect/
│   ├── visa/
│   └── gh_.../
├── interim/             enregistrements au format commun (records_<source>.jsonl), avec taxonomie et split
└── processed/           jeux prêts à l'entraînement : tuiles YOLO 640 px, listes train/val/test, manifestes
    ├── p1_tiles_v1/
    ├── p1_pku_fullimg/
    ├── p2_visa_seg/
    ├── p2_spots/
    └── p2_solder_cls/
```

`interim/` et `processed/` sont **régénérés** par :

```bash
python src/data_preprocessing.py            # Partie 1
python src/data_preprocessing.py --part 2   # Partie 2
```

## Points d'attention découverts à l'audit

- **PKU** : les 1 386 images annoncées sont 693 originales + 693 copies tournées ; chaque carte est une seule photo avec des défauts collés numériquement. Découpage **par carte** (test : cartes 06 et 11).
- **DsPCBSD+** : le découpage d'origine est aléatoire par image ; découpage refait par grappes de hash perceptuel pour éviter les quasi-doublons entre entraînement et test.
- **DeepPCB** : découpage refait par groupe de cartes.
- **Taxonomie** : les classes des quatre jeux de cartes nues sont réunies en 11 classes (`configs/taxonomy.yaml`).

Le détail (tailles, échelle en px/mm, déséquilibre, labels suspects, fuites) est dans `results/audit/` et `docs/JOURNAL.md` (O001, O003).
