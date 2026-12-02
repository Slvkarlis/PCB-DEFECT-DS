# Échantillons de test de la plateforme

Un fichier par module. Chaque résultat ci-dessous a été **obtenu en faisant passer le fichier dans la vraie plateforme**
(`scripts/make_samples.py`, détail dans `resultats_attendus.json`), le 27/11/2026, sur ce PC (CPU).

Lancer la plateforme : `./.venv/Scripts/python.exe -I app/server.py` puis http://127.0.0.1:8000, onglet **Inspection**.

| # | Fichier(s) | Réglages dans l'interface | Résultat attendu | Ce que ça teste |
|---|---|---|---|---|
| 1 | `01_carte_nue_deeppcb.jpg` (vérité : `01_carte_nue_deeppcb_verite.txt`) | Type **Carte nue**, Échelle **×1**, Sensibilité **Standard** | **NON CONFORME**, 10 défauts : 1 court-circuit, 1 coupure, 1 morsure, 2 éperons, 2 cuivre en trop, 3 trous d'épingle — **exactement** les 10 défauts annotés | détecteur de défauts E013, gravité, verdict. ⚠ DeepPCB a servi à l'entraînement (≈ 66 % des groupes) : impossible de vérifier sur ce PC si le groupe 00041 était en train ou en test → **démonstration, pas une mesure** |
| 1b | même photo | Sensibilité **Haut rappel** | 12 détections : les 10 mêmes + **2 en pointillés** (« haut rappel ») qui sont de **fausses** alarmes | mode haut rappel |
| 2 | `02_carte_nue_gerber_photo.jpg` + Gerber `02_carte_nue_gerber.gbr` | Carte nue, champ **Gerber** | NON CONFORME ; alignement ECC 0,99 ; **6 écarts** au plan (3 cuivre manquant, 3 cuivre en trop) = les 6 défauts injectés | comparaison Gerber (expérimental, carte synthétique) |
| 3 | `03_pcba_pcb3_broches_tordues.jpg` | Type **Carte assemblée** | **À VÉRIFIER** ; produit **pcb3** reconnu ; score 1,67 > seuil 1,04 ; **zone A1 sur les broches tordues** ; carte de chaleur (case « anomalies ») | anomalies PatchCore |
| 4 | `04_pcba_pcb4_anomalie.jpg` | Carte assemblée | À VÉRIFIER ; produit pcb4 ; score 1,25 > 1,03 ; 2 zones | anomalies, autre produit |
| 5 | `05_pcba_pcb2_normale.jpg` | Carte assemblée | **CONFORME** ; produit pcb2 ; score 0,86 < 0,95 | carte normale ⚠ image d'**entraînement** (référence du produit) : test de bon fonctionnement, pas une mesure |
| 6 | `06_composants_rf100.jpg` + BOM `06_bom_exacte.csv` | Type **Automatique**, champ **BOM** | routée « assemblée » ; ≈ 77 composants ; BOM **ÉCARTS** : connecteurs OK (2/2), IC 10 pour 11, condensateurs 40 pour 23, résistances 25 pour 16 | détection de composants (C04) + BOM. La BOM est **exacte** (tirée des annotations) : les écarts sont des **erreurs de comptage du modèle** (≈ 54 % d'erreur sur le test, voir docs ; sur cette photo C04 compte **moins bien** que l'ancien C02 : une seule photo ne mesure rien) |
| 6b | même photo + `06_bom_erronee.csv` | idem | ÉCARTS plus nets : IC **10 pour 20** (manquant), transistors 0 pour 3 | la BOM signale une vraie différence |
| 7 | `07_identification_pcb3_tournee.jpg` | D'abord onglet **Cartes** : ajouter `03_pcba_pcb3_broches_tordues.jpg` comme référence (nom « Capteur IR », type assemblée) ; puis inspecter la photo 7 en Automatique | carte **identifiée « Capteur IR »** malgré rotation 12°, zoom ×0,8 et assombrissement ; photo **redressée** sur la référence (rotation ≈ 12°, échelle 1,25) ; anomalies : **À VÉRIFIER**, produit pcb3, score ≈ 1,6 > 1,04, zone A1 sur les broches tordues | identification ORB + RANSAC, puis redressement avant PatchCore (D-P25). Sans carte dans la bibliothèque, la même photo donne « produit inconnu » → NON ÉVALUÉ |

Sur les photos 5 et 6, regardez aussi la carte **Marquages** (OCR expérimental) : la plupart des circuits intégrés sont
« trop petits » ou mal lus — c'est la limite décrite dans `docs/PLATEFORME.md` § 9.11.

## Origine des fichiers (tous publics)

| Fichier | Source | Licence |
|---|---|---|
| 01 | DeepPCB, groupe 00041 (image de test + annotations), dépôt GitHub `tangsanli5201/DeepPCB` | MIT |
| 02 | carte et Gerber **synthétiques** générés par `scripts/plat_30_gerber_synthetic.py` | — |
| 03, 04, 05, 07 | VisA (Amazon), produits pcb2, pcb3, pcb4 ; 07 = 03 tournée / réduite / assombrie | CC BY 4.0 |
| 06 | RF100 « printed-circuit-board », image de test n° 38 (jamais vue à l'entraînement) | CC BY 4.0 |
