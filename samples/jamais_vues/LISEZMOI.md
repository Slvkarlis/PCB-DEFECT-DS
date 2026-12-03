# Images jamais vues à l'entraînement, pour chaque module

Préparées et passées dans la plateforme le 03/12/2026 (CPU, ce PC). Lancer la plateforme :
`./.venv/Scripts/python.exe -I app/server.py` puis http://127.0.0.1:8000, onglet **Inspection**.

| Module | Dossier | Jamais vu ? |
|---|---|---|
| Défauts (carte nue) | `.` (ce dossier) | oui : groupes de **test** DeepPCB 12100, 50600, 90100 (`configs/data_p1.yaml`) |
| Composants + BOM | `composants/` | oui : split **test** RF100 « printed-circuit-board » (voir réserve plus bas) |
| Identification | `identification/` | module sans entraînement (ORB + RANSAC) ; cartes du test RF100 |
| Comparaison Gerber | `gerber/` | cartes synthétiques **nouvelles** (graine 20261203 ; l'évaluation utilisait la graine 0) |
| Anomalies PCBA, OCR | — | **non testables** : modèles absents de `models/` |

---

## 1. Défauts sur carte nue (`*_test.jpg`)

Réglages : **Carte nue**, Échelle **×1**, Sensibilité **Standard**.
`*_verite.txt` = annotations `x1 y1 x2 y2 classe` (1 coupure, 2 court-circuit, 3 morsure, 4 éperon, 5 cuivre en trop, 6 trou d'épingle).

| Image | Défauts annotés | Trouvés (IoU ≥ 0,5, bonne classe) | Fausses alarmes |
|---|---|---|---|
| 12100000 | 7 | 7 | 0 |
| 12100010 | 5 | 4 | 0 |
| 12100020 | 8 | 8 | 0 |
| 50600000 | 7 | 7 | 0 |
| 50600010 | 5 | 5 | 1 |
| 50600020 | 5 | 5 | 2 |
| 90100000 | 6 | 6 | 0 |
| 90100010 | 12 | 11 | 3 |
| 90100020 | 8 | 8 | 0 |
| **Total** | **63** | **61 (96,8 %)** | **6** |

Même station d'acquisition que l'entraînement (DeepPCB) : sur une station vraiment nouvelle (PCB-Defect),
le détecteur échoue sans adaptation (`reports/rapport_partie1.md`).

## 2. Composants + BOM (`composants/`)

Réglages : Type **Automatique**, mettre `<image>_bom_exacte.csv` dans le champ **BOM**.
Les BOM sont tirées des annotations RF100 (donc exactes) ; `annotations.json` donne le compte complet.

Comptes **modèle / annotés** pour les types de la BOM :

| Image | Résistances | Condensateurs | Circuits intégrés | Connecteurs | Transistors |
|---|---|---|---|---|---|
| rf100_test_00002 | 21 / 101 | 86 / 147 | 24 / 23 | 3 / 4 | 1 / 0 |
| rf100_test_00057 | 29 / 1 (+ 14 réseaux, modèle : 4) | 18 / 14 | 37 / 35 | 11 / 6 | — |
| rf100_test_00074 | 75 / 274 | 113 / 190 | 19 / 17 | 0 / 5 | 13 / 20 |
| rf100_test_00075 | 108 / 212 | 110 / 87 | 14 / 15 | 14 / 7 | 2 / 11 |

Les 4 cartes sont routées « assemblée » ; la BOM donne **À VÉRIFIER** sur les 4.
Les **circuits intégrés** sont bien comptés (écart ≤ 2) ; les **petites résistances et condensateurs** des cartes
denses sont fortement sous-comptés (jusqu'à 3,6 fois moins) — cohérent avec l'erreur de comptage ≈ 54 % du rapport.

Réserve : l'audit (`reports/platform/components_dataset_audit.json`) a trouvé 4 images du test RF100
quasi identiques à des images d'entraînement. Leur liste n'est pas conservée et le fichier d'entraînement
n'a pas été retéléchargé : on ne peut pas exclure qu'une des images ci-dessus en fasse partie (risque ≈ 4/80).

## 3. Identification (`identification/`)

1. Onglet **Cartes** : ajouter chaque `*_reference.jpg` (un nom au choix, type assemblée).
2. Onglet **Inspection** : analyser `*_a_identifier.jpg` (Type Automatique, case « Identifier » cochée).

| Photo à identifier | Transformation | Résultat |
|---|---|---|
| rf100_test_00009 | rotation 15°, ×0,75, plus claire | **identifiée**, 1 235 points communs (l'autre carte : 7) |
| rf100_test_00039 | rotation −9°, ×0,85, plus sombre | **identifiée**, 1 962 points communs (l'autre carte : 6) |

Les cartes de test ajoutées à la bibliothèque pour la mesure ont été supprimées ensuite.

## 4. Comparaison Gerber (`gerber/`, expérimental)

Réglages : **Carte nue**, mettre `<carte>.gbr` dans le champ **Gerber**.
`*_defauts_injectes.json` = les 10 défauts injectés par carte (5 cuivre manquant, 5 cuivre en trop ; 3 grands et 2 petits de chaque).

| Carte | Alignement ECC | Défauts trouvés (≤ 0,8 mm) | Fausses alarmes | Verdict |
|---|---|---|---|---|
| carte_synth_1_simple | 0,993 | 7 / 10 | 0 | NON CONFORME |
| carte_synth_2_difficile (sérigraphie, flou, bruit) | 0,993 | 6 / 10 | 2 | À VÉRIFIER |

Synthétique = optimiste : de vraies photos ajoutent reflets, vernis, sérigraphie réelle.

---

## Origine et licences
- DeepPCB : GitHub `tangsanli5201/DeepPCB`, MIT.
- RF100 « printed-circuit-board » : Hugging Face `Francesco/printed-circuit-board` (split test), CC BY 4.0.
- Cartes Gerber : générées par `make_gerber` / `make_photo` de `scripts/plat_30_gerber_synthetic.py`.
