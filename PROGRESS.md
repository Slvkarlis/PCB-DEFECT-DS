# PROGRESS — état d'avancement du projet

> Ce fichier permet de reprendre le travail exactement où il s'est arrêté (nouvelle session, contexte perdu).
> Les décisions et résultats détaillés sont dans `JOURNAL.md`. Mise à jour à chaque étape.

## Plateforme PCB Intelligence (2026-11-27, branche `platform`)
- Suivi complet dans **`docs/PLATEFORME.md`** (document vivant : audit, décisions D-P01…, résultats, feuille de route).
- Machine actuelle : Ryzen 3 3200U, 2 cœurs, 10 Go, **sans GPU**, Python 3.14 (`.venv` recréé). Entraînements : **Colab**.
- `src/pcbdet/data/` n'avait jamais été versionné (`.gitignore`) : **restauré en entier** depuis `pcb_code.zip` (Drive, 9 nov.), parité vérifiée (D-P15). `data_p1_tiles.zip` et `data_p2.zip` sont aussi sur Drive (tuiles P1 et jeux P2 prêts pour Colab).
- **Composants (2026-11-27 soir)** : NB10 exécuté sur Colab ; C02 (YOLO11s 1280 px, remplacé le 02/12 par C04) intégré dans `models/components/` : mAP50 test 0,447, erreur de comptage ≈ 56 % (comptage indicatif), 2,2 s/photo sur ce PC. Détails : `docs/PLATEFORME.md` § 9.7.
- Assistant : Claude vision optionnel (`PCB_ASSISTANT=claude` + `pip install anthropic` + clé), désactivé par défaut.
- **Nuit du 27/11** : anomalies PCBA (Colab NB11 : PatchCore 10 % / 1 %, PaDiM, EfficientAD ; PatchCore 1 % intégré en ONNX dans `models/pcba/`), mode haut rappel, Gerber expérimental (`service/gerber.py`), OCR expérimental (`service/ocr.py`, modèles OpenCV zoo dans `models/ocr/`), C03 (`colab/NB10b_composants_C03.ipynb`), tests (`tests/test_new_modules.py`), guide TP PDF (`docs/guide/`). Résultats : `docs/PLATEFORME.md` § 9.8–9.11.
- **02/12** : pas de GPU Colab gratuit (essayé le 1er et le 2 décembre). Notebooks **Kaggle** générés par `scripts/plat_32_make_kaggle.py` : `kaggle/K01_composants.ipynb` (C04 = C02 avec YOLO11m, puis C03 ; meilleur en validation exporté, installé seulement s'il bat C02) et `kaggle/K02_efficientad.ipynb` (EfficientAD-S). Lancés sur Kaggle (GPU T4, Save & Run All ; K02 sur un seul GPU). **Résultats** : C04 (YOLO11m) bat C02 en validation (erreur de comptage 50,6 % contre 53,2 %) → **installé** dans `models/components/` (test : mAP50 0,511, comptage 54,3 % ; 6,7 s/photo sur ce PC) ; C03 moins bon (54,5 %), non installé ; EfficientAD-S I-AUROC moyen 0,958 contre 0,963 pour PatchCore 1 %, non installé (`docs/PLATEFORME.md` § 9.7, § 9.8, D-P26).
- **01/12** : redressement de pcb1 étudié sur CPU (`scripts/plat_28_pcba_alignment_tolerance.py`, `scripts/plat_29_pcba_orientations.py`) : VisA a photographié pcb1 dans **deux orientations** (64 % connecteur en bas) et le redressement retournait ces photos. Orientations apprises par produit essayées (`pcba.py`, champ `orientations`) : moitié B pcb1 station 92 % / 34 % → 69 % / 8 %, recadrées inchangées (40 % de fausses alarmes) ; **non déployé** (règle fixée d'avance). Reste : banques pcb1 / pcb2 sur photos redressées (Colab GPU) (`docs/PLATEFORME.md` § 9.8).
- **28/11 (nuit)** : essai de seuils choisis sur photos **redressées** de la moitié A de VisA (406 photos via Colab CPU, `colab/NB13_visa_moitie_A.ipynb`, `scripts/plat_27_pcba_aligned_thresholds.py`) : sur la moitié B, fausses alarmes 32 % → 3,5 % mais anomalies trouvées 92 % → 44 % (pcb1 / pcb2 : 10 % / 12 %). Le score redressé de pcb1 / pcb2 sépare mal (I-AUROC A 0,79 / 0,69) : un seuil ne peut pas le corriger. **Non déployé**, analyseur inchangé (`docs/PLATEFORME.md` § 9.8).
- **28/11 (soir)** : redressement mesuré sur photos **jamais vues** (moitié B de VisA, 396 photos récupérées par Colab CPU, `colab/NB12_visa_moitie_B.ipynb`, analysées sur ce PC par `scripts/plat_26_pcba_alignment_halfB.py`) : photos recadrées jugées 131 → 396, anomalies trouvées 35 % → 92 %, mais fausses alarmes 32 % (pcb1 40 %, pcb2 70 %, pcb3/pcb4 ≈ 10 %) ; sur photos de station la politique déployée passe de 7,5 % à 14,5 % de fausses alarmes (pcb1). Politique non modifiée ; correctif prévu : seuils choisis sur photos redressées de la moitié A (`docs/PLATEFORME.md` § 9.8, R4).
- **28/11** : anomalies PCBA — une photo tournée / zoomée d'une carte **identifiée** est redressée sur sa référence avant PatchCore (D-P25) : sur 72 cas, anomalies jugées 15 → 36 / 36, détectées 13 → 34 / 36, normales conformes 5 → 35 / 36 (`scripts/plat_24_pcba_alignment_eval.py`, `docs/PLATEFORME.md` § 9.8). 28 tests verts. Colab : GPU toujours refusé (quota gratuit) → EfficientAD et C03 toujours en attente.
- Suite possible : essai sur vraies photos (cartes assemblées, cartes nues + Gerber, puces en gros plan) ; mesurer la précision du haut rappel sur les prédictions de validation ; ajouter un produit PCBA à partir de photos de station.

## Où en est-on ? (dernière mise à jour : 2026-11-12, midi)
- **Les 15 étapes du plan sont faites.** Il n'y a plus de travail obligatoire en attente.
- **Modèle final P1 : E013** (YOLO26s + tous les négatifs, nouvelle fusion), exporté en ONNX dans `models/final/`. Démo relancée sur l'ONNX : `reports/demo/`.
- **Rapports :** `reports/rapport_partie1.md` et `reports/rapport_partie2.md`.
- **Cours complet :** chapitres 00 à 17 dans `cours/`, sans aucun `[… À INSÉRER]`. Nouveaux chapitres : 00 (introduction), 10 (erreurs, généralisation, adaptation), 14 (système combiné), 15 (bilan).
- **Matinée du 12/11 (CPU uniquement, aucun GPU) :**
  - étude de résolution refaite avec la fusion corrigée ;
  - `p1_11_compare.py` passé sur la nouvelle fusion ;
  - analyse des erreurs de E013 sur le test ;
  - contrôle des doublons E111/E112 (`scripts/p2_14*.py`) ;
  - figures d'adaptation (`fig24`, `fig25`) ;
  - courbe « taille de la photo » du tableau de bord mise à jour.

  Détails dans le JOURNAL, sections du 2026-11-12 (O007, O008).
- **Tableau de bord :** https://claude.ai/artifact/MP2xwRcrWzLiLJH9PTAVZD. Tous les chiffres sont à jour.
- **Décisions laissées à l'utilisateur (pistes, chapitre 15.3) :**
  1. Plancher de seuil à 0,05 pour `scratch` et `foreign_object_conductor` : +17 points de précision, −3 à −4 points de rappel (O007).
  2. RT-DETR (E009) en « mode haut rappel » : mesurer d'abord sa vitesse ONNX sur CPU.
  3. Refaire l'adaptation depuis E013 au lieu de E004 (1 nuit GPU, **avec accord explicite**).
  4. Un jeu PCBA réel (SolDef_AI) si une clé Kaggle est fournie.

## Environnement (vérifié le 2026-11-08)
- Windows 10 Pro, AMD Ryzen 7 2700 (8 cœurs / 16 threads), 32 Go RAM, ~64 Go libres sur C:.
- **GPU local : NVIDIA GeForce RTX 4060 Ti 8 Go**. Le formulaire disait « non » ; les entraînements se font en local (JOURNAL D001).
- Python 3.12.0 via `.venv` (créé avec `py -3.12 -m venv .venv`). Toujours utiliser `./.venv/Scripts/python.exe -I` depuis la racine du projet.
- Versions exactes : `requirements-lock.txt` (torch 2.12.0+cu130, torchvision 0.27.0+cu130, ultralytics 8.4.208, sahi 0.14.0, albumentations 2.0.8).
- Le paquet `pcbdet` est installé en mode éditable (`pip install -e .`).

## Données (dans `data/raw/`, non versionnées)
| Dossier | Source | Rôle | Licence |
|---|---|---|---|
| `dspcbsd/` | DsPCBSD+ (Figshare 24970329) | entraînement principal | CC BY 4.0 |
| `pku/` | PKU-Market-PCB (Dropbox des auteurs) | entraînement complémentaire | pas de licence explicite |
| `deeppcb/` | DeepPCB (GitHub) | entraînement + paires de référence | MIT |
| `pcbdefect/` | PCB-Defect (Mendeley vdj74sngvn) | **TEST FINAL UNIQUEMENT** | CC BY 4.0 |
| `visa/` | VisA (S3 Amazon), pcb1 à pcb4 | Partie 2 | CC BY 4.0 |
| `gh_hugh-98_spotsDatasets/` | joints de soudure AOI, boîtes VOC (1 classe « spot ») | Partie 2 (localisation des joints) | pas de licence explicite |
| `gh_furkanulger_solder-joint-dataset/` | vignettes de joints, 5 classes | Partie 2 (classification des joints) | pas de licence explicite |
| `gh_zhouyongbing125-rgb_PCB-solder-joint-dataset/` | 50 images, classes non documentées | non utilisé | pas de licence explicite |

Jeux **inaccessibles sans compte** (aucune clé Kaggle ou Hugging Face sur la machine) : SolDef_AI (Kaggle), PCB-AoI (Kaggle), VISION Datasets (HF gated ; PCB_1 = PKU de toute façon), Real-IAD (sur demande), PCBA multi-échelle (IEEE DataPort).

## Fichiers produits (où regarder)
- `data/interim/records_final_<source>.jsonl` : enregistrements nettoyés, avec taxonomie et split.
- `data/processed/p1_tiles_v1/` : tuiles YOLO, `manifest.csv`, listes `list_*.txt`.
- `data/processed/p1_pku_fullimg/` : photos PKU entières pour E000.
- `data/interim/records_visa.jsonl` : VisA pcb1-4 avec les moitiés `test_a` et `test_b`.
- `reports/audit/` : audit complet (CSV, figures, planches, taxonomie, fuites).
- `experiments/<ID>_<nom>/` : config, entraînement, prédictions en cache (`preds/`), évaluations (`eval/`), erreurs (`errors/`).

## Plan d'exécution
Légende : [x] fait, [~] en cours, [ ] à faire.

### Phase 0 — Environnement et données
- [x] 0.1 à 0.4 Environnement, recherche des jeux, téléchargements vérifiés, squelette du projet.

### Phase 1 — PCB nus
- [x] 1. Audit (`scripts/p1_01_audit.py`, résultats dans JOURNAL O003).
- [x] 2. Taxonomie unifiée + vérification visuelle + nettoyage (D004, D005).
- [x] 3. Normalisation d'échelle, tuiles, négatifs, splits sans fuite (D006–D008).
- [x] 3b. E000, E000b, étude de résolution.
- [x] 4. Baseline E001 (+ graines E010, E011).
- [x] 5. Ablations E002–E009 ; modèle final E004 (D014).
- [x] 6. LOSO E020–E022, test PCB-Defect, analyse des erreurs (E004, puis E013) ; adaptation E030–E039.
- [x] 7. Inférence : ONNX + seuils par classe (`models/final/`), démo relancée (`reports/demo/`).
- [x] 8. Rapport `reports/rapport_partie1.md`.

### Phase 2 — Cartes assemblées (PCBA)
- [x] 9. Audit PCBA (O004, O005) : VisA chargé (anomalies : melt, missing, scratch, bent / missing, extra, wrong place, damage, burnt).
- [x] 10. Anomalies : E100, E101 (meilleur, I-AUROC 0,989), E102.
- [x] 11. Supervisé : E110, E111, E112. Doublons vérifiés : E112 a 7,5 % de copies exactes, sans effet sur le score ; la validation de E111 surestime le test (0,99 contre 0,86).
- [x] 12. Référence : E050, E120 (+ zones manuelles pcb4).
- [x] 13. Fusion sur la moitié B (PatchCore + supervisé : 95,4 % / 7,5 %).
- [x] 14. Bilan comparatif `reports/rapport_partie2.md`.

### Phase 3 — Cours
- [x] 15. `cours/` : chapitres 00 à 17, figures, glossaire, bilan des 5 problèmes.

## Conventions
- Expériences numérotées `E000`… (Partie 1), `E050` (référence, cartes nues), `E100`… (Partie 2).
- Graine globale : 42 (variance : 43, 44). Évaluations faites avec notre code sur les images originales complètes.
