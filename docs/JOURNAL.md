# JOURNAL du projet — décisions, expériences, problèmes

Format : chaque entrée est datée et numérotée. **D** = décision, **O** = observation, **E** = expérience, **P** = problème rencontré.
Quand un résultat contredit une hypothèse de départ, c'est signalé par **⚠ CONTRADICTION**.

---

## 2026-11-08 — Phase 0 : environnement et données

### D001 — Entraîner en local sur le GPU découvert (au lieu de Colab)
- **Constat :** le formulaire indique « GPU local : non », mais `nvidia-smi` détecte une **NVIDIA GeForce RTX 4060 Ti (8 Go de VRAM)**, pilote 617.14, et PyTorch l'utilise (≈ 18 TFLOPS mesurés en fp16).
- **Décision :** faire tous les entraînements en local. Je ne bascule pas sur Colab.
- **Justification :** pas d'allers-retours de fichiers, des itérations bien plus rapides, et une carte au moins aussi rapide qu'une T4 de Colab gratuit. Les ablations (≈ 15–20 entraînements) deviennent faisables en autonomie.
- **Contraintes :** 8 Go de VRAM limitent la taille du lot pour les gros modèles (RT-DETR, YOLO-m). Sous Windows, le chargeur de données Ultralytics impose le garde `if __name__ == "__main__":` dans les scripts.
- **Secours :** un notebook Colab sera fourni pour rejouer un entraînement ailleurs.

### D002 — Environnement virtuel propre `.venv` avec PyTorch CUDA
- **Constat :** l'installation Python globale contient `torch 2.12.0+cu130`, mais **`torchvision 0.27.0+cpu`**, une version sans CUDA. La NMS (`torchvision.ops.nms`), utilisée par Ultralytics pendant la validation, aurait échoué sur des tenseurs GPU.
- **Décision :** créer `.venv` (Python 3.12.0) et y installer `torch==2.12.0` et `torchvision==0.27.0` depuis l'index cu130 de PyTorch. Le test de NMS sur GPU passe.
- **Justification :** la reproductibilité. L'environnement global est chargé (transformers, etc.) et ne doit pas être modifié.

### O001 — Inventaire et licences des données
| Source | Contenu vérifié | Licence | Rôle retenu |
|---|---|---|---|
| DsPCBSD+ (Figshare 24970329) | 10 259 JPG (10 148 en 226×226 et 111 en 108×108), 20 276 boîtes, 9 classes (SH, SP, SC, OP, MB, HB, CS, CFO, BMFO), formats YOLO et COCO cohérents, split 8 208 / 2 051 **aléatoire par image** | CC BY 4.0 | entraînement principal |
| PKU-Market-PCB (PCB_DATASET.zip) | 693 images annotées (XML VOC), 6 classes, **10 cartes de référence sans défaut** (`PCB_USED/`), plus 693 **copies tournées** (`rotation/`) sans annotation | aucune licence explicite (usage recherche) | entraînement complémentaire |
| DeepPCB (GitHub, MIT) | 1 500 paires modèle/test de 640×640 **binarisées**, 6 classes, 11 groupes, environ 48 px/mm (README) | MIT | source optionnelle et paires de référence |
| PCB-Defect (Mendeley, 2025) | 230 images scannées à 1 600 dpi (≈ 63 px/mm), cartes simple face artisanales sans vernis épargne, 1 704 boîtes, COCO avec une **catégorie fantôme id 0** issue de Roboflow | CC BY 4.0 | **test final uniquement** |
| VisA (S3 Amazon) | 12 catégories dont pcb1 à pcb4, masques pixel, CSV de split officiels | CC BY 4.0 | Partie 2 |

- **Remarque (piège de fuite n° 1) :** les « 1 386 images » de PKU sont 693 originales plus leurs 693 copies tournées. Mélanger les deux dans un split aléatoire mettrait la même carte et le même défaut en entraînement et en test. **Décision :** ignorer `rotation/`, puisque nous faisons nos propres augmentations, et découper PKU **par carte** (identifiant `01`…`12` dans le nom de fichier).
- **Remarque (piège de fuite n° 2) :** le split d'origine de DsPCBSD+ est aléatoire par image, et les recadrages peuvent provenir de la même carte. Il faudra un contrôle de quasi-doublons (hash perceptuel) et un split par groupe.
- **Préfixes de DsPCBSD+ :** `S_`, `Y_`, `E_`, sans préfixe, `AAA`. Ce sont probablement des lots ou des lignes de production. Leur signification reste à vérifier visuellement.

### O002 — Dépôt de référence `ChungKein4320/pcb-defect-detection-benchmark`
- Il fusionne DeepPCB, DsPCBSD et HRIPCB (= PKU) en **6 classes**, en supprimant les classes DsPCBSD non partagées. Il n'utilise **ni tuiles ni évaluation leave-one-source-out**.
- Son meilleur modèle est RT-DETR-L, avec un mAP50-95 de 0,66 sur l'ensemble fusionné, mais de 0,54 sur DsPCBSD et 0,52 sur HRIPCB. YOLOv11s obtient 0,576. La variante P2 (avec CBAM et BiFPN) n'apporte presque rien (0,5764 contre 0,5761).
- **À retenir :** comparer par source, et ne pas se fier au score fusionné. Leur split n'est pas groupé par carte, ce qu'ils signalent eux-mêmes comme une limite.

### D003 — Version de YOLO
- L'utilisateur demande « YOLO11s (ou la version Ultralytics la plus récente) ». La version installée (8.4.208) propose **YOLO26**, sans NMS, avec une assignation de labels pensée pour les petits objets et un fichier officiel `yolo26-p2.yaml`.
- **Décision :** baseline en **YOLO11s**, pour rester comparable à la 1re tentative et au dépôt de référence. **YOLO26s** est testé comme une ablation à part entière (une seule variable). S'il gagne, les ablations suivantes partent de lui.

---

## 2026-11-08 — Étapes 1 à 3 : audit, taxonomie, nettoyage, échelle, découpage, tuiles

### O003 — Résultats de l'audit (`scripts/p1_01_audit.py`, sorties dans `results/audit/`)
- **Cohérence des fichiers.** Les labels COCO et YOLO de DsPCBSD+ sont strictement identiques (10 259 images, 0 écart). Les tailles déclarées dans les XML de PKU correspondent aux images. PCB-Defect ne présente ni rotation EXIF ni boîte hors de l'image. Ses images vont en réalité de 1540×1285 à 5971×5236 px, et non de « 800×600 à 6000×4000 » comme annoncé.
- **Déséquilibre des classes.** Le rapport entre la classe la plus et la moins fréquente vaut 5,0 dans DsPCBSD+ (SP 4 584 contre SH 915). Il vaut 1,04 dans PKU, 1,33 dans DeepPCB et 1,45 dans PCB-Defect. Les classes de DsPCBSD+ dépendent aussi fortement du préfixe de fichier : le lot `E_` est surtout composé de coupures (OP), le lot `Y_` de HB et de BMFO.
- **Nombre de cartes distinctes.**
  - PKU : 10 cartes seulement, avec les 10 photos de référence sans défaut.
  - DeepPCB : 11 groupes.
  - PCB-Defect : 22 dessins de circuit (identifiant en tête du nom d'origine, par exemple `61-1-4.png`), et non « 230 cartes uniques ».
  - DsPCBSD+ : inconnu, car aucun identifiant de carte n'est fourni.
- **Échelle estimée (px/mm).**
  - PKU : par carte, avec le pas des pastilles (2,54 mm) mesuré par transformée de Hough sur les photos de référence et vérifié visuellement (`scale_pku_boards.jpg`). Les cartes 01, 04, 05 et 06 sont à **22,4 px/mm**, les cartes 07, 08 et 09 à **27,2**, les cartes 10, 11 et 12 à **39–40,6**. Les photos n'ont donc pas toutes été prises à la même distance.
  - PCB-Defect : le scanner annonce 1 600 dpi, soit **63 px/mm**. Le pas mesuré donne 58 px/mm (médiane sur 92 images valides). La largeur de piste typique mesurée est de 30,5 px (P10–P90 : 22–36), ce qui correspond à des pistes de 20 mil entre 58 et 63 px/mm.
  - DeepPCB : **48 px/mm**, valeur indiquée par les auteurs. Les pistes y font 8,5 px (≈ 0,18 mm).
  - DsPCBSD+ : la résolution n'est pas publiée. Les trous percés font 18 px (médiane) et les pistes 6,5 à 10,5 px. Si les vias font 0,25–0,3 mm, on obtient **≈ 60 px/mm**, valeur retenue comme *hypothèse* (plage plausible : 40–100).
- **Taille des défauts.** C'est le résultat clé (`defect_sizes.png`).

  | Source | Médiane √(l×h) native | Taille physique médiane |
  |---|---|---|
  | DsPCBSD+ | 20 px (P5 = 8,8 px) | ≈ 0,34 mm |
  | DeepPCB | 34 px | 0,72 mm |
  | PKU | 66 px | 2,4 mm |
  | PCB-Defect | 85 px | 1,36 mm |

  Les tailles **physiques** varient d'environ un facteur 10 entre sources, parce que les technologies de carte diffèrent et parce que les défauts de PKU sont synthétiques et grossiers. Dans PKU, la taille des défauts en *pixels* est à peu près constante d'une carte à l'autre (48–80 px) malgré des px/mm qui varient du simple au double : les défauts ont été dessinés en pixels.
- **Contrôles automatiques des labels.**
  - DsPCBSD+ : 329 boîtes « énormes » (plus de 50 % de l'image, dont 294 rayures CS qui couvrent une zone rayée entière), 41 très allongées, 14 conflits de classe (même défaut étiqueté deux fois avec deux classes, IoU > 0,7) et 3 boîtes dégénérées.
  - PCB-Defect : 19 boîtes très allongées (bandes de cuivre parasite, légitimes).
  - PKU et DeepPCB : aucun signalement.
- **Quasi-doublons (hash perceptuel, distance de Hamming).**
  - PKU : **14 922 paires à distance 0** sur 693 images. Toutes les images d'une même carte sont la même photo, avec un défaut synthétique ajouté à un endroit différent. Un découpage aléatoire par image serait une fuite massive.
  - DsPCBSD+ : 250 paires à distance 0, dont 73 à cheval sur son split d'origine. Certaines montrent le même motif de circuit, d'autres sont seulement des recadrages génériques.
  - DeepPCB : son split officiel n'est **pas groupé par carte** (7 groupes sur 11 ont des images en train et en test).

### D004 — Taxonomie unifiée (11 classes, `configs/taxonomy.yaml`), vérifiée visuellement
- Planches comparatives : `results/audit/taxonomy/<classe>.jpg` (une ligne par source).
- `open`, `short`, `mouse_bite`, `spur` et `spurious_copper` sont visuellement cohérentes dans les 4 sources. Seules leurs tailles et leurs formes diffèrent (le cuivre parasite de PCB-Defect forme par exemple de longues bandes).
- **« missing hole » (PKU) ≠ « hole breakout » (DsPCBSD+ HB) ≠ « missing_pad » (PCB-Defect)**, vérifié sur les planches :
  - HB : trou percé décentré qui entame l'anneau.
  - missing_hole : pastille sans trou, synthétique.
  - missing_pad : anneau de cuivre incomplet en forme de C.
  Ce sont trois classes distinctes.
- `missing_pad` n'existe dans aucune source d'entraînement. Sur PCB-Defect, elle est évaluée **sans tenir compte de la classe** (« le défaut est-il trouvé ? »). C'est un test de généralisation à un type de défaut inconnu.
- Les classes propres à une source (pin_hole pour DeepPCB, missing_hole pour PKU, HB, CS, CFO et BMFO pour DsPCBSD+) ne sont évaluées que sur la source qui les annote. L'absence de label ne prouve pas l'absence de défaut.
- Je garde les 4 classes de DsPCBSD+ que le dépôt de référence supprime. Cela représente 9 885 défauts, soit près de la moitié des données réelles.

### D005 — Politique de nettoyage (`src/pcbdet/data/cleaning.py`)
- Boîtes dégénérées (côté < 2 px) : supprimées (3).
- Conflits de classe : on garde la première étiquette et on supprime l'autre (7).
- Boîtes débordant de l'image : rognées (371 dans DsPCBSD+).
- Rayures en zone entière et bandes allongées : **conservées mais signalées**. Ce sont de vraies annotations de « région ». Elles seront analysées à part.
- Les boîtes supprimées restent dans les enregistrements, avec un drapeau `dropped:*`, pour la traçabilité.
- Les erreurs non détectables automatiquement (défauts non annotés, mauvaise classe) seront chassées après le premier modèle : les faux positifs de haute confiance seront examinés à la main.

### D006 — Normalisation d'échelle : « taille apparente des défauts », pas « px/mm physique » ⚠ CONTRADICTION
- **Hypothèse de départ (utilisateur) :** normaliser l'échelle entre sources, c'est-à-dire ramener toutes les images au même nombre de px/mm.
- **Ce que montre l'audit :** à px/mm égal, les défauts de DsPCBSD+ (≈ 0,2–0,4 mm) et ceux de PKU (≈ 2–3 mm, boîtes) différeraient d'un facteur 10 en pixels. Aucune valeur commune ne convient. À ≥ 60 px/mm, PKU devrait être agrandi jusqu'à 8 000 px de large, avec des défauts de 150 px ou plus. À ≈ 25 px/mm, les défauts de DsPCBSD+ tomberaient à 4–8 px.
- **Décision :** facteur d'échelle **par source**, choisi pour que la taille *apparente* médiane des défauts soit d'environ 30 px. C'est la plage où YOLO est le plus efficace (P3, pas de 8 px).
  - DsPCBSD+ : ×1,416 (226 → 320 px, médiane 28 px).
  - PKU : ×0,5 (médiane 32 px).
  - DeepPCB : ×1,0 (34 px).
  Après normalisation, les pistes font 8,5 à 15 px dans toutes les sources. C'est ce qui servira à estimer automatiquement l'échelle d'une image inconnue (largeur de piste visée ≈ 12 px). Pour PCB-Defect (pistes de 30,5 px), on obtient un facteur ≈ 0,39, soit des défauts d'environ 33 px.
- **À tester :** sensibilité du rappel au facteur d'échelle, et comparaison entre estimation automatique, facteur « idéal » et multi-échelle sur PCB-Defect.

### D007 — Découpage par carte ET par source, sans fuite (`configs/data_p1.yaml`)
- **PKU, par carte.** Test : cartes 06 et 11. Validation : 09 et 10. Entraînement : 01, 04, 05, 07, 08 et 12. Chaque échelle (22, 27, 40 px/mm) est représentée en entraînement.
- **DeepPCB, par groupe.** Test : 12100, 50600 et 90100. Validation : 12000, 12300 et 44000. Entraînement : les 5 autres. Le split officiel n'est pas utilisé, car il mélange les groupes.
- **DsPCBSD+, par grappe de hash perceptuel** (Hamming ≤ 4, 9 605 groupes, le plus grand de 98 images). Découpage glouton stratifié par classe et par préfixe, 70/10/20. Limite connue : sans identifiant de carte, deux recadrages différents d'une même carte peuvent tomber dans deux splits. Le « test DsPCBSD+ » mesure donc des *zones* jamais vues, pas forcément des *cartes* jamais vues.
- **PCB-Defect :** test final uniquement.
- **Contrôles :** 0 groupe à cheval sur deux splits, et 0 paire de quasi-doublons (hash ≤ 4) entre splits pour DsPCBSD+, PKU et DeepPCB (`results/audit/leakage.json`).

### D008 — Tuiles et négatifs (`scripts/p1_03_prepare_dataset.py`)
- Tuiles de 640 px avec 20 % de chevauchement (128 px communs), la dernière tuile collée au bord. Une boîte coupée est gardée si au moins 40 % de son aire est visible. Sinon, le fragment visible est **peint en gris** : ce n'est ni un positif ni un faux « fond ».
- Les petits recadrages de DsPCBSD+ sont mis à l'échelle puis assemblés **2×2 dans une tuile de 640** (collage), au lieu d'être agrandis par YOLO, ce qui casserait l'échelle.
- Jeu obtenu : 5 269 tuiles positives en entraînement, et seulement **1 965 négatives disponibles** (PKU et DeepPCB). DsPCBSD+ n'a aucun négatif : les auteurs ont retiré les images sans défaut.
- Ablation des négatifs : 0 %, 15 % (baseline) et « tous » (≈ 27 %). Les ratios de 30 % et 50 % sont impossibles sans fabriquer de faux négatifs.

### D009 — Protocole d'entraînement commun
- SGD, lr0 0,01, momentum 0,937, décroissance 5e-4, 3 époques de chauffe, mosaïque coupée sur les 10 dernières époques. L'optimiseur est **fixé** : en mode `auto`, Ultralytics change d'optimiseur selon le nombre d'itérations, ce qui ajouterait une variable cachée entre expériences.
- Augmentations communes : retournements horizontal et vertical (une carte n'a pas de « haut »), mosaïque, échelle ±50 %, translation 10 %, jitter HSV par défaut. Albumentations 2.0.8 est installé, donc Ultralytics applique ses augmentations légères par défaut (flou, CLAHE et niveaux de gris, à 1 %).
- **Toute évaluation se fait sur les images originales complètes** avec notre propre code (`src/pcbdet/eval/detection.py`), dont l'AP est **identique à pycocotools** à 1e-17 près (test sur 5 graines × 4 tranches de taille × 3 classes). Les métriques de validation d'Ultralytics (calculées sur tuiles) ne servent qu'à surveiller l'entraînement.

### P001 — Problèmes rencontrés (résolus)
- Les listes d'images Ultralytics : les chemins `./…` sont résolus par rapport au dossier **de la liste**. Les listes sont donc écrites à la racine du jeu de tuiles (`list_*.txt`).
- Les très longues commandes shell avec heredoc échouent : il y a probablement une limite de longueur. J'écris les longs textes avec l'outil d'écriture de fichiers.

### D010 — Pré-enregistrement du protocole de test final (PCB-Defect), avant toute évaluation dessus
- PCB-Defect ne sert ni à l'entraînement, ni au choix du modèle, ni au réglage des seuils.
- **Stratégie d'échelle retenue pour le déploiement : « calibrée »**, c'est-à-dire un facteur unique égal à la médiane des estimations automatiques (largeur de piste ramenée à 12 px), calculée sur les images *sans leurs labels*. C'est l'équivalent de la calibration ponctuelle d'un nouveau poste d'inspection.
- Les stratégies « native », « image entière 640 », « auto par image » et « multi-échelle » sont rapportées comme **analyses**. La stratégie « oracle » utilise les labels pour fixer l'échelle : c'est une borne de référence, jamais un choix.
- Les seuils par classe seront fixés sur la **validation** (DsPCBSD+, PKU et DeepPCB), puis appliqués tels quels à PCB-Defect.
- La classe `missing_pad`, inconnue à l'entraînement, est évaluée sans tenir compte de la classe.

### E000 — Reproduction de la 1re tentative (YOLO11n, photos PKU entières réduites à 640 px)
- Entraînement : 146 époques (arrêt anticipé), meilleure époque 106. Validation sur les cartes 09 et 10 : mAP50 0,859.
- **Test (cartes 06 et 11, jamais vues), notre évaluateur sur images entières :** mAP50 0,765 et mAP50-95 0,335. En mode « classe ignorée », au seuil 0,25 : rappel 0,875, précision 0,43, **5,8 fausses alarmes par image**. Les **2 cartes saines sont signalées à tort**.
- Par classe : spur AP50 0,56, mouse_bite 0,71, open 0,78, missing_hole 0,81, spurious_copper 0,82, short 0,90. La précision au seuil 0,25 est très basse pour spurious_copper (0,23), mouse_bite (0,29) et spur (0,40).
- On retrouve donc les problèmes (4), défauts manqués, et (5), bruit et fausses alarmes, décrits par l'utilisateur. La part de chaque cause sera établie par E000b et l'étude de résolution.

### E050 — Comparaison à une référence sur cartes nues (`scripts/p1_09_reference_bare.py`)
- **Constat clé sur PKU :** une image défectueuse est **la même photo que la carte saine, avec des défauts collés numériquement**. Hors des boîtes, l'écart moyen est de ≈ 2 niveaux de gris (bruit JPEG), et aucun pixel ne diffère de plus de 30. C'est la preuve chiffrée du problème (2) : défauts synthétiques et fonds identiques. Cela explique aussi les scores saturés (≈ 99 % mAP50) publiés sur PKU.
- La méthode consiste à recaler l'image sur la référence (ORB + RANSAC, puis ECC), à calculer la différence de couleur Lab, à seuiller, puis à transformer les zones connexes en boîtes. Le seuil est choisi sur la validation pour viser 95 % de rappel.

  | Test | AP (IoU ≥ 0,1) | Défauts trouvés | Précision | Fausses alarmes par image |
  |---|---|---|---|---|
  | PKU (cartes 06, 11) | 0,961 | **98,4 %** | 0,97 | 0,16 |
  | DeepPCB (groupes de test) | 0,868 | 95,6 % | 0,52 | 5,4 |

  Pour DeepPCB, une ouverture morphologique de 3 px absorbe le léger désalignement des images binaires. Les fausses alarmes viennent des bords mal alignés.
- À IoU ≥ 0,5, le rappel tombe à 7,5 % pour PKU : les boîtes de vérité terrain de PKU sont **beaucoup plus larges** que les pixels réellement modifiés. C'est une seconde preuve de labels lâches.
- **Limite fondamentale :** il faut une image de référence parfaitement alignée **de la même carte**. Cette méthode est impuissante sur un nouveau dessin de circuit.


---

## 2026-11-08 (soir) — Partie 2, étape 9 : données PCBA (préparées en parallèle des entraînements de la Partie 1)

### O004 — Disponibilité réelle des jeux PCBA proposés
| Jeu | Statut | Détail |
|---|---|---|
| VisA pcb1–pcb4 | ✅ téléchargé (CC BY 4.0) | ~900 cartes normales d'entraînement par catégorie ; test ≈ 100 normales + 100 anomalies avec masques pixel |
| SolDef_AI | ❌ Kaggle uniquement (+ miroir Roboflow) | demande un compte : aucune clé Kaggle sur la machine |
| PCB-AoI | ❌ Kaggle | idem |
| VISION Datasets | ❌ Hugging Face avec accès conditionné | et de toute façon PCB_1 = HRIPCB = **PKU** (cartes nues), PCB_2 = 7 classes anonymes |
| Real-IAD | ❌ accès sur demande | — |
| PCBA multi-échelle (IEEE DataPort) | ❌ compte IEEE | — |
| PCBSPDefect (PolyU) | ❌ introuvable en téléchargement direct | — |
| **Remplaçants ouverts trouvés (GitHub)** | ✅ téléchargés | `hugh-98/spotsDatasets` : 1 095 images AOI, 5 367 boîtes de **joints de soudure** (une seule classe) ; `furkanulger/solder-joint-dataset` : 3 389 vignettes de joints en 5 classes (normal 2 735, court-circuit 300, manque de soudure 148, composant décalé 114, excès de soudure 92). Pas de licence explicite : usage recherche, pas de redistribution. |

- **Conséquence :** la détection supervisée « de soudure » (étape 11) est faite en deux briques ouvertes, la **localisation des joints** (E111) et leur **classification** (E112). La segmentation supervisée des anomalies PCBA se fait sur VisA (E110), où les masques le permettent.
- **Si l'utilisateur fournit une clé Kaggle**, SolDef_AI (instance segmentation de soudures) pourra être ajouté avec le même pipeline.

### O005 — Audit VisA (`scripts/p2_09_audit_pcba.py`, `results/partie2/audit_pcba.json`)
- Images : 1 404×1 070 (pcb1, pcb2), 1 562×960 (pcb3), 1 358×1 104 (pcb4).
- Types d'anomalies :
  - pcb1–3 : *melt* (fondu), *missing* (manquant), *scratch* (rayure), *bent* (patte tordue).
  - pcb4 : *missing*, *extra* (composant en trop), *wrong place* (mal placé), *damage*, *burnt* (brûlé), *scratch*, *dirt* (saleté). Une image peut avoir plusieurs types.
- **Défauts minuscules :** ils couvrent en médiane 0,2 à 0,9 % de l'image. Leurs régions font environ 19 à 29 px (√aire) en médiane, et 4 à 7 px au 10e centile, à pleine résolution. À l'entrée standard de 256 px de PatchCore (× 0,18), une région de 20 px fait environ 3,6 px, soit moins d'une case de la grille de caractéristiques (pas de 8). C'est le même problème de résolution qu'en Partie 1, d'où l'expérience E101 à 512 px.

### D011 — Protocole commun de la Partie 2 (comparaison honnête des trois approches)
- Le test officiel VisA de chaque catégorie (≈ 100 normales + 100 anomalies) est coupé en deux moitiés **stratifiées par type d'anomalie** (graine 42) :
  - **moitié A** : entraînement du supervisé (80 % / 20 % pour l'entraînement et la validation, plus 400 cartes normales d'entraînement comme négatifs), choix des seuils, apprentissage de la fusion ;
  - **moitié B** : **comparaison finale** des trois approches et de leur combinaison. Rien n'y est réglé.
- Les méthodes non supervisées (PatchCore, DINOv2, référence) n'apprennent que sur les ~900 cartes **normales** d'entraînement.
- Les mêmes métriques valent pour tous : I-AUROC, P-AUROC, PRO (sur des cartes de 256 × 256), plus le rappel et le taux de fausses alarmes au seuil choisi sur la moitié A. Les résultats PatchCore sont aussi donnés sur le test officiel complet, pour se comparer à la littérature.

### D012 — Taxonomie PCBA
Deux niveaux.
- **Image** : normal / anormal, ce que voient les trois approches.
- **Type** : manquant, en trop, mal placé ou décalé, inversé, fondu ou brûlé ou endommagé, patte tordue, rayure, saleté ; pour la soudure, excès, manque ou court-circuit.

Seul le supervisé peut nommer le type. La référence peut dire « manquant / décalé / inversé » par ses contrôles de composants. Les anomalies ne disent que « anormal ici ».

### E000 (suite) — Analyse des erreurs de la 1re tentative (`scripts/p1_07_error_analysis.py`, seuil 0,25, cartes PKU 06 et 11)
- **Faux négatifs (95 sur 610 défauts) :** 33 détectés mais sous le seuil, 23 mal localisés (IoU entre 0,1 et 0,5), 19 mal classés, 20 complètement ratés. Les plus touchés sont spur, mouse_bite et open.
- **Faux positifs (742) :** 673 sur du fond, 35 mal localisés, 30 mal classés, 4 doublons.
- ⚠ **Les 673 fausses alarmes de fond ne sont que 26 emplacements distincts.** Sur la carte 06, il y en a 611, réparties sur 24 emplacements répétés dans ses 62 photos. Sur la carte 11, il y en a 62, sur 2 emplacements. Comme toutes les images d'une carte PKU sont la même photo, **une erreur systématique devient ~60 fausses alarmes**. La plus fréquente est une pastille dont le trou est en partie rempli de soudure, prise pour un `missing_hole` avec une confiance d'environ 0,75 (`errors/test_whole_imgsz640_fp_bg_pku.jpg`).
- **Conséquence de mesure :** sur PKU, le nombre de fausses alarmes « par image » est gonflé par la duplication. Pour PKU, je rapporte désormais aussi le nombre d'**emplacements distincts de fausses alarmes par carte**, une mesure plus proche de ce que verrait un opérateur.

---

## 2026-11-09 — Reprise après interruption

### P002 — Toutes les tâches de fond arrêtées (fin de session / machine, ~22 h 40 le 08/11)
- **État retrouvé le 09/11 à 14 h 50.** E000, E000b, E050 et PatchCore pcb1 à pcb3 étaient terminés. E001 était bloqué à 85 % de sa 1re époque après 26 min : le GPU était partagé avec PatchCore et l'étude de résolution, d'où une contention très forte. L'étude de résolution était partielle.
- **Décision 1 :** **une seule tâche GPU à la fois**, via un script maître séquentiel et relançable (`scripts/run_all.sh`). Chaque étape est sautée si elle est déjà faite. Seul le recalage VisA (E120), qui tourne sur CPU, part en parallèle.
- **Décision 2 (budget) :** pour rattraper ~16 h perdues, toutes les expériences de détection de la Partie 1 (E001 à E022) passent de 60 à **40 époques** (arrêt anticipé après 15 époques sans progrès). La règle est la même pour la baseline et toutes les ablations, donc les comparaisons restent valides. Seule la valeur absolue peut être un peu inférieure à un entraînement long. Le modèle final pourra être réentraîné plus longtemps.

### E100 — PatchCore WRN50 à 256 px (résultats partiels, pcb1 à pcb3)
| Catégorie | I-AUROC (test officiel) | P-AUROC | PRO | Rappel / fausses alarmes sur B (seuil réglé sur A pour 95 % de rappel) |
|---|---|---|---|---|
| pcb1 | 0,962 | 0,997 | 0,926 | 0,94 / 0,10 |
| pcb2 | 0,943 | 0,986 | 0,882 | 0,92 / — |
| pcb3 | 0,957 | 0,987 | 0,853 | 0,98 / 0,22 |
- La localisation est très bonne (P-AUROC ≥ 0,986). Le tri image (I-AUROC 0,94 à 0,96) est un peu sous la valeur de référence connue pour pcb1 (≈ 0,985, article SoftPatch+). C'est probablement dû à la résolution de 256 px : E101 à 512 px le testera.
- Le coût est de 10 min d'ajustement par catégorie (dont le *coreset* sur GPU partagé) et de 0,06 à 0,1 s par image.

### D013 — Bascule des entraînements sur Google Colab (demande de l'utilisateur, 09/11 15 h 20)
- L'utilisateur préfère ne pas utiliser son GPU local. Les processus GPU locaux sont arrêtés.
- `scripts/make_colab_package.py` produit `notebooks/colab/` : 3 archives à déposer sur Drive (code, tuiles P1, données P2), **7 notebooks** et une notice `notebooks/colab/LISEZMOI.md`.
  - NB01 : E001, E010, E011
  - NB02 : E002, E004, E005
  - NB03 : E006, E007, E008
  - NB04 : E020, E021, E022 (LOSO)
  - NB05 : E003, E009
  - NB06 : E110, E111, E112
  - NB07 : E100 pcb4, E102, E101, et l'évaluation de E110
- Les notebooks écrivent directement dans `Drive/pcb-detection/experiments`. `scripts/train.py` saute les expériences terminées et **reprend automatiquement** depuis `last.pt` celle qui a été interrompue. Chaque notebook crée une archive `retours/NBxx.zip` à rapatrier dans `notebooks/colab/retours/`.
- **En local, uniquement sur CPU** (`PCBDET_DEVICE=cpu`) : recalage VisA (E120), fin de l'étude de résolution, puis évaluation et analyse des modèles rapatriés.

### E000/E000b — Étude de résolution complète (`scripts/p1_06_resolution_study.py`, cartes PKU de test, YOLO11n)
- **A. Changer `imgsz` à l'inférence du modèle « image entière » (E000)** : mAP50 0,765 (640, son échelle d'entraînement) → 0,657 (960) → 0,469 (1 280) → 0,191 (1 920) → 0,032 (2 560). Le modèle tuilé (E000b) a le même comportement si on change son facteur (0,849 à ×0,5, 0,397 à ×0,25). **Un détecteur ne marche qu'à l'échelle apparente où il a appris.**
- **B. Les mêmes défauts dans des images plus ou moins grandes (recadrages autour des défauts).** Rappel à IoU 0,5 :

  | Taille de l'image donnée | Image entière → 640 (1re tentative) | Tuiles à échelle fixe |
  |---|---|---|
  | 640 px | **0,007** | 0,85 |
  | 1 024 px | 0,34 | 0,90 |
  | 1 536 px | 0,73 | 0,88 |
  | 2 048 px | 0,87 | 0,88 |
  | photo entière | 0,88 | 0,89 |

  C'est **la démonstration du problème (1)**. Avec la 1re tentative, un recadrage voit ses défauts agrandis par le redimensionnement à 640, donc à la mauvaise taille, et ils disparaissent. Le pipeline tuilé donne le même rappel quelle que soit la taille de l'image.
- **⚠ Nuance du diagnostic :** sur les photos PKU entières, l'« effondrement de résolution » ne coûte que peu de rappel (0,877 contre 0,893), car ses défauts restent assez gros même à ×0,22. La cause principale du problème (1) est le **décalage d'échelle** entre entraînement et inférence, plus que la perte de résolution. Le tuilage règle les deux à la fois. Le gain en AP50 « défaut trouvé » est en revanche net : de 0,737 à 0,872.

### E120 — Comparaison à une référence sur VisA (CPU) : nettement moins bonne que PatchCore
| | I-AUROC (test officiel) | P-AUROC | PRO |
|---|---|---|---|
| pcb1 | 0,78 | 0,82 | 0,73 |
| pcb2 | 0,91 | 0,91 | 0,68 |
| pcb3 | 0,69 | 0,95 | 0,75 |
| pcb4 | 0,87 | 0,86 | 0,53 |
| moyenne | 0,81 | — | — |

- Le recalage est bon (corrélation ECC médiane 0,89 à 0,94), mais les variations normales de couleur, de reflets et de position fine des composants produisent de fortes différences. Contrairement à PKU, il n'existe pas ici de photo de référence identique au pixel près.
- **Problème :** la détection automatique des composants sur la carte dorée n'a trouvé **aucune zone** (`n_rois = 0`). L'hypothèse « couleur dominante = carte nue » échoue sur VisA. Les contrôles « manquant, décalé, inversé » sont donc à refaire. C'est du travail CPU, en cours.

---
## 2026-11-10 / 11 — Entraînements en local (nuits 1 et 2) puis évaluations

### P003 — Retour au GPU local
Colab et Kaggle étant indisponibles, l'utilisateur a autorisé les entraînements sur sa RTX 4060 Ti, en deux lots de nuit (`scripts/nights/nuit1.sh`, `nuit2.sh`), un seul travail GPU à la fois. La nuit 2 a été mise en pause à la demande (après l'époque 8 de E003), puis reprise depuis `last.pt` sans perte. YOLO11m (E003) et RT-DETR-l (E009) ont pris 5 à 6 h chacun, contre 35 à 60 min pour un YOLO « s ».

### E001–E011 — Ablations (validation, images complètes, notre évaluateur ; `results/partie1/ablations_val_long.csv`)
| Exp. | Variante | Trouvés IoU 0,1 | Trouvés IoU 0,5 | Petits IoU 0,5 | FP / image | Cartes saines en alarme |
|---|---|---|---|---|---|---|
| E001/E010/E011 | baseline YOLO11s, 3 graines | 0,861 / 0,863 / 0,874 | 0,719 / 0,732 / 0,728 | 0,57–0,59 | 0,63–0,66 | 0,20 / 0,18 / 0,11 |
| E002 | YOLO11n | 0,842 | 0,681 | 0,50 | 0,76 | 0,18 |
| E003 | YOLO11m | 0,877 | 0,750 | 0,61 | 0,70 | 0,20 |
| E004 | YOLO26s | 0,867 | 0,739 | 0,60 | **0,59** | 0,16 |
| E005 | tête P2 | 0,861 | 0,727 | 0,58 | 0,67 | 0,17 |
| E006 | augmentations photométriques | 0,846 | 0,689 | 0,53 | 0,76 | 0,17 |
| E007 | 0 % de négatifs | 0,864 | 0,716 | 0,56 | 0,87 | **0,61** |
| E008 | tous les négatifs | 0,869 | 0,723 | 0,57 | 0,68 | **0,07** |
| E009 | RT-DETR-l | 0,857 | 0,600 | 0,47 | 1,53 | 0,13 |

- Écart-type entre graines : 0,007 en rappel IoU 0,1, 0,014 en mAP50. La plupart des variantes restent dans ce bruit.
- **Ce qui compte vraiment : les négatifs** (cartes saines). Sans eux, 61 % des cartes saines déclenchent une alarme ; avec tous, 7 %. Cela confirme le problème (5) et sa cause.
- Les augmentations de couleur (E006) dégradent légèrement. La tête P2 n'aide pas les petits défauts. RT-DETR s'effondre sur PKU en image complète (AP50 0,10) malgré un bon score sur tuiles : ses boîtes se dégradent après fusion des tuiles.
- **D014 — Modèle final : E004 (YOLO26s)**. Meilleur compromis sur la validation (AP50 agnostique 0,718, FP/image 0,59, petits 0,60), 6 fois plus rapide à entraîner que YOLO11m pour un résultat équivalent. Amélioration possible non testée : YOLO26s + tous les négatifs.

### Test interne (cartes jamais vues des 3 sources, E004)
- Rappel IoU 0,1 / IoU 0,5 / FP par image : DeepPCB 0,98 / 0,96 / 0,37 ; PKU 0,99 / 0,89 / 1,55 ; DsPCBSD+ 0,77 / 0,54 / 0,65. Ensemble : 0,85 / 0,69 / 0,63.
- Par taille (IoU 0,1) : < 16 px 0,53 ; 16–32 px 0,88 ; 32–64 px 0,93 ; ≥ 64 px 0,88. Par classe, l'éperon est le plus faible (0,78).
- **Comparaison avec la 1re tentative (mêmes photos PKU de test)** : rappel 0,875 → 0,890 ; FP par photo 5,8 → 1,55 ; précision 0,43 → 0,74.
- Export ONNX (`models/final/`) : parité ONNX/PyTorch à 0,001 près en AP50 ; CPU 0,2 s par tuile 640 (1,2 s pour une photo PKU complète). Correction d'un bug de type float64/float32 dans la NMS du backend ONNX.

### E020–E022 et PCB-Defect — ⚠ Pas de généralisation à une nouvelle source (contredit l'hypothèse « plus de données = généralisation »)
- Modèle entraîné **sans** une source, testé sur elle (rappel IoU 0,1) : DeepPCB 0,28 (contre 0,98 vue), PKU 0,15 avec 120 fausses alarmes par image, DsPCBSD+ 0,09. Vérifié visuellement (`results/partie1/figures/loso_examples.jpg`) : ce n'est pas un bug.
- **PCB-Defect (test final, pré-enregistré)** : rappel IoU 0,5 ≤ 1,5 % pour toutes les stratégies d'échelle, y compris l'oracle. Le modèle produit des boîtes géantes sur ces scans de cartes faites main (`results/partie1/figures/pcbdefect_examples.jpg`). La 1re tentative E000 fait de même (≈ 0).
- Conclusion : le problème (3) n'est **pas** résolu par le pipeline supervisé. Un détecteur supervisé ne fonctionne que dans le domaine d'acquisition qu'il a vu. Pistes : quelques images annotées de la nouvelle station (adaptation fine), ou méthodes sans étiquettes (référence, PatchCore) qui s'entraînent sur des cartes saines de la station.

### Partie 2 — E101, E110 et fusion (`results/partie2/fusion_E101_*.csv`)
- PatchCore 512 px (E101) : I-AUROC 0,990 / 0,980 / 0,987 / 0,998, moyenne **0,989** ; PRO 0,939. Meilleur que 256 px (0,964) et DINOv2 (0,965).
- E110 (YOLO-seg, supervisé) évalué comme les autres : I-AUROC moyen 0,984 sur la moitié B, PRO 0,72.
- **Correction d'un biais dans `p2_13_fusion.py`** : E110 a été entraîné sur 80 % de la moitié A, donc ses scores y sont flatteurs. Les normalisations, seuils et poids de fusion sont maintenant ajustés uniquement sur les 82 images de A que E110 n'a pas vues (42 anomalies), regroupées sur les 4 cartes.
- Moitié B, seuil visé 95 % de rappel : PatchCore seul 88,8 % détectées / 4,5 % de cartes saines en alarme ; supervisé seul 97,4 / 15,5 ; référence 94,5 / 69 ; **PatchCore + supervisé 95,4 / 7,5** (I-AUROC 0,997). Toutes les anomalies de B sont trouvées par au moins une méthode. Le type le plus difficile reste « pièce manquante » (86 %).
- Contrôles de composants sur pcb4 avec zones dessinées à la main : manquant 30/30, décalé 28/30, aucun faux sur 29/30 cartes saines ; une rotation est détectée comme anomalie dans 28/30 cas mais rarement classée « inversée » (4/30). Sur les vraies anomalies de type composant, 47/73 touchées.

### Tableau de bord
Page de résultats lisible (français, sans jargon) : https://claude.ai/artifact/MP2xwRcrWzLiLJH9PTAVZD. Les CSV source sont produits par `make_dash_csv.py` (scratchpad) à partir des fichiers d'évaluation.

### P004 — Réévaluation des deux essais GPU proposés (2026-11-11, sans calcul GPU)
- **YOLO26s + tous les négatifs.** Sur YOLO11s, passer à tous les négatifs (E008 contre E001) fait tomber les cartes saines en alarme de 19,6 % à 7,0 % (validation, 214 cartes saines), sans perte de rappel (R10 0,861 → 0,869, dans le bruit des graines ±0,007). Les fausses alarmes par image sur cartes défectueuses ne bougent pas (0,64 → 0,68). Attendu pour E004 (15,9 %) : environ 5 à 8 %. Gain probable mais limité au problème (5) ; rien sur (3) ni sur les défauts minuscules (4). Attention : sur 214 cartes, les graines seules font varier ce taux de 11 % à 20 %.
- **Référence par médiane de copies sur PCB-Defect : piste rétrogradée.** Vérification visuelle (`results/audit/pcbdefect_layout50_copies.jpg`) : un groupe « layout_50 » contient en réalité **plusieurs dessins différents**, chacun en 2 ou 3 copies seulement, parfois tournées ou en miroir. Avec 2 copies, une médiane ne peut pas trancher laquelle porte le défaut. La gravure artisanale rend aussi chaque bord de piste différent, et sur VisA la comparaison à une référence donnait déjà 69 % de cartes saines en alarme. De plus, aucun seuil ne pourrait être réglé sur PCB-Defect sans toucher au test final (D010).
- **Piste jugée la plus réaliste pour le problème (3) :** adaptation fine avec quelques images annotées de la nouvelle station. Cela impose un nouveau protocole déclaré à l'avance : séparation de PCB-Defect **par dessin** (quelques dessins pour l'adaptation, les autres pour le test), PCB-Defect cessant d'être un test « jamais vu ».

### P005 — ⚠ Bogue trouvé dans la fusion des tuiles (2026-11-11, soir)
- **Symptôme :** boîtes géantes sur PCB-Defect, boîtes « lâches » sur DsPCBSD+ (525 faux négatifs classés `poor_box` dans l'analyse des erreurs), effondrement de RT-DETR après fusion.
- **Cause :** la fusion « greedy NMM » (union des boîtes qui se recouvrent, mesure IoS) était appliquée à **toutes** les boîtes brutes, jusqu'à une confiance de 0,001. Une petite boîte sûre d'elle, située dans une grande boîte quasi nulle (IoS = 1), était remplacée par l'union, c'est-à-dire la grande boîte, **en gardant le bon score**.
- **Diagnostic** (`scripts/p1_13_merge_diagnostic.py`, prédictions brutes sans fusion, puis chaque règle appliquée hors ligne ; `results/partie1/merge_diagnostic/`). Validation E004, toutes sources :

  | Règle de fusion | AP50 agn. | Trouvés, bonne boîte (R50) | Trouvés, à peu près (R10) | Fausses alarmes/image |
  |---|---|---|---|---|
  | NMM IoS (ancienne) | 0,718 | 0,739 | 0,867 | 0,59 |
  | NMM IoS, union seulement si score ≥ 0,8 × chef | 0,870 | **0,858** | 0,896 | **0,30** |
  | NMS IoS | 0,870 | 0,858 | 0,896 | 0,30 |
  | NMS IoU | 0,893 | 0,864 | 0,900 | 0,35 |

  DsPCBSD+ seul : R50 0,54 → 0,75. Les « boîtes lâches » de DsPCBSD+ venaient donc surtout de **notre** bogue, pas des annotations. La conclusion de O00x/E004 sur ce point est corrigée.
- **Hors domaine, le bogue n'explique pas tout.** PCB-Defect (calibré) : R10 0,02 → 0,08 au mieux. Taille médiane des boîtes prédites : 1 060 px → 447 px, contre 85 px pour la vérité terrain. Le modèle lui-même produit des boîtes 5 fois trop grandes. LOSO, nouvelle règle : PKU R10 0,095, DsPCBSD+ 0,088, DeepPCB 0,25, quasi inchangés. **Le problème (3) est donc bien un écart de domaine.**

### D016 — Nouvelle règle de fusion par défaut : NMM IoS avec `min_ratio = 0,8`
- Choisie sur la **validation** (jamais sur un test). Elle égale NMS IoS et garde l'intention initiale (recoller un défaut coupé entre deux tuiles quand les deux moitiés sont sûres). NMS IoU a un rappel légèrement supérieur, mais double les fausses alarmes sur PKU (0,19 → 0,44).
- `TiledPredictor(merge_min_ratio=0.8)` par défaut. Les nouveaux caches portent le suffixe `_mr0.8`, les anciens sont conservés. **Tous les chiffres de la Partie 1 sont réévalués avec cette règle** (nuit 3). Les ablations restent comparables entre elles, car l'ancienne règle s'appliquait à toutes.

### O006 — Les augmentations de couleur ne suffisent pas à généraliser
- E006 (YOLO11s + augmentations photométriques fortes) sur PCB-Defect, nouvelle règle : fausses alarmes 2,1 par image contre 8,2 pour E004, et boîtes de bonne taille (102 px contre 85), mais rappel R10 de 0,065 seulement. Le modèle devient plus prudent, sans pour autant reconnaître les défauts.

### D015 — Protocole pré-enregistré : adaptation à une nouvelle station (PCB-Defect), avant tout résultat
- **Question :** combien d'images annotées d'une nouvelle station faut-il pour que le détecteur y fonctionne ?
- **Découpage par dessin** (`data/processed/p1_adapt_pcbdefect/split.json`, graine 42, figé) :
  - adaptation : layouts 52, 55, 59, 65, 82 (53 images) ;
  - dev (choix de l'époque) : layout 62 (16 images) ;
  - **test : les 16 autres layouts (161 images)**, les seuls chiffres rapportés.
  - Sous-ensembles emboîtés de 5 ⊂ 10 ⊂ 25 ⊂ 53 images.
- **Entraînement :** on part de E004. Tuiles à l'échelle calibrée (0,46, sans étiquettes). Autant de tuiles « rappel » de l'entraînement d'origine que de tuiles nouvelles, pour éviter l'oubli. « missing_pad » est grisé (zone ignorée). SGD lr0 0,002 ; époques 200 / 120 / 80 / 60 pour 5 / 10 / 25 / 53 images (≈ 1 000 à 3 000 itérations). Meilleure époque choisie sur le dev.
- **Expériences :** E032 (5), E030 (10), E033 (25), E031 (53), graine 42. Variance : E034 et E035 (10, graines 43 et 44), E036 et E037 (53, graines 43 et 44). Base robuste : E012 (YOLO26s + augmentations photométriques), puis E038 (10) et E039 (53) adaptés depuis E012.
- **Mesures :**
  - PCB-Defect test (stratégie calibrée, nouvelle fusion), par classe, par taille et par layout. Rappel de « missing_pad » à part.
  - Comparaison au point zéro : E004 et E012 sur les mêmes 161 images.
  - **Contrôle d'oubli :** test d'origine (DsPCBSD+, PKU, DeepPCB) avant et après adaptation.
- **Critère de succès annoncé :** R50 ≥ 0,5 sur les layouts de test avec ≤ 2 fausses alarmes par image, et une perte ≤ 0,03 de R50 sur le test d'origine.
- **Limite assumée :** PCB-Defect n'est plus un test « totalement jamais vu ». Les 16 layouts de test le restent.

### Résultats nuit 3 (2026-11-12, fin à 3 h 10, aucune erreur)

#### E030–E039 — ✅ L'adaptation à une nouvelle station fonctionne (protocole D015)
PCB-Defect, 16 layouts de test jamais vus (161 images), stratégie calibrée, nouvelle fusion. Les scores portent sur les **5 types connus** (1 025 défauts ; `results/partie1/adaptation_pcbdefect_shared.csv`).

| Images annotées | Exp. (graines) | Trouvés, bonne boîte (R50) | À peu près (R10) | Alarmes justes | Fausses alarmes/image |
|---|---|---|---|---|---|
| 0 | E004 | 0,02 | 0,07 | 0,02 | 9,3 |
| 5 | E032 | 0,60 | 0,70 | 0,51 | 3,6 |
| 10 | E030/E034/E035 | 0,70 / 0,72 / 0,72 | 0,80–0,81 | 0,73–0,77 | 1,4–1,7 |
| 25 | E033 | 0,79 | 0,87 | 0,80 | 1,3 |
| 53 | E031/E036/E037 | 0,84 / 0,85 / 0,84 | 0,89–0,91 | 0,82–0,85 | 1,0–1,2 |

- **Avec 53 images annotées, le modèle atteint sur la nouvelle station le même niveau que sur les sources d'origine (≈ 0,85).** L'écart entre graines est d'environ ±0,01.
- **Par classe (R50, 53 images, E031) :** court-circuit 0,92, piste coupée 0,91, cuivre en trop 0,93, éperon 0,85, morsure 0,68 (la plus difficile, comme partout).
- **Par taille :** petits 0,71, moyens 0,71, grands 0,77 (7 défauts minuscules seulement, non interprétable).
- **Par layout :** de 0,57 à 0,82 (médiane 0,71, tous types confondus). Aucun dessin n'échoue.
- **« missing_pad » (jamais appris, grisé à l'entraînement) :** rappel R10 de 0,16 → 0,01–0,05. Attendu : le modèle apprend que ce n'est pas l'un de ses types. Une nouvelle classe exige ses propres annotations.
- **Critère pré-enregistré.**
  - « R50 ≥ 0,5 avec ≤ 2 fausses alarmes/image » : atteint **dès 10 images**. R50 = 0,59–0,61 en comptant aussi missing_pad, 0,70–0,72 sur les types connus.
  - « Oubli ≤ 0,03 de R50 sur le test d'origine (0,844) » : **partiellement**. 5 images −0,055 ; 10 images −0,035 à −0,044 ; 25 images −0,014 ; 53 images −0,020 à −0,036. La perte vient surtout de DsPCBSD+ (0,77 → 0,70–0,75).
  - Conséquence pratique : **un modèle adapté par station**. Le modèle général est gardé pour les sources d'origine.
- **Base « robuste » E012 (augmentations photométriques) : pas d'avantage.** Point zéro : R50 0,06 (fausses alarmes 1,3 au lieu de 9,3, mais aucun défaut trouvé en plus). Après adaptation : 10 images 0,65 (contre 0,70–0,72 depuis E004), 53 images 0,83 (contre 0,84–0,85). Sur le test d'origine : 0,835 contre 0,844. Piste close.
- **Conclusion sur le problème (3) :** aucune astuce d'entraînement ne rend le détecteur bon sur une station inconnue « gratuitement » (LOSO réévalué : R50 0,01 à 0,08). En revanche, **10 images annotées suffisent pour un premier déploiement utilisable, 25 à 50 pour retrouver le niveau nominal.** C'est la réponse d'ingénierie au problème (3) : une procédure de mise en service par station.

#### Réévaluation de toutes les expériences avec la nouvelle fusion (validation, toutes sources)

| Exp. | Variante | AP50 agn. | R50 | R10 | Alarmes justes | Fausses alarmes/img | R50 petits | R50 minuscules | Cartes saines en alarme |
|---|---|---|---|---|---|---|---|---|---|
| E001/E010/E011 | YOLO11s (3 graines) | 0,854–0,863 | 0,852–0,863 | 0,893–0,904 | 0,86–0,88 | 0,30–0,34 | 0,85–0,86 | 0,43–0,45 | 0,11–0,20 |
| E002 | YOLO11n | 0,848 | 0,842 | 0,882 | 0,86 | 0,36 | 0,84 | 0,43 | 0,18 |
| E003 | YOLO11m | 0,848 | 0,868 | 0,906 | 0,84 | 0,41 | 0,86 | 0,46 | 0,20 |
| E004 | YOLO26s | 0,870 | 0,858 | 0,896 | 0,88 | 0,30 | 0,86 | 0,43 | 0,16 |
| E005 | tête P2 | 0,864 | 0,856 | 0,892 | 0,86 | 0,35 | 0,85 | 0,44 | 0,17 |
| E006 | photométrie | 0,854 | 0,844 | 0,886 | 0,85 | 0,37 | 0,83 | 0,47 | 0,17 |
| E007 | 0 négatif | 0,821 | 0,858 | 0,905 | 0,81 | 0,51 | 0,85 | 0,43 | **0,61** |
| E008 | tous négatifs | 0,861 | 0,865 | 0,906 | 0,87 | 0,33 | 0,86 | 0,45 | **0,07** |
| E009 | RT-DETR-l | 0,882 | **0,904** | **0,965** | 0,73 | 0,84 | **0,91** | **0,72** | 0,13 |
| E012 | YOLO26s + photométrie | 0,868 | 0,848 | 0,890 | 0,88 | 0,31 | 0,84 | 0,44 | 0,18 |
| E013 | **YOLO26s + tous négatifs** | **0,885** | 0,867 | 0,905 | **0,89** | **0,27** | 0,87 | 0,47 | **0,03** |

- **RT-DETR (E009) ne « s'effondre » pas.** Son effondrement venait du bogue de fusion. Il a le meilleur rappel, surtout sur les défauts minuscules (0,72 contre 0,43–0,47). En contrepartie : 2,8 fois plus de fausses alarmes, 5 fois le coût d'entraînement, et une inférence CPU plus lourde. C'est un candidat « mode haut rappel » si les fausses alarmes sont acceptables (à mesurer en ONNX CPU).
- Les autres conclusions des ablations tiennent. Les négatifs restent le levier n° 1 contre les alarmes sur cartes saines. La taille du modèle, la tête P2 et la photométrie restent dans le bruit des graines.

### D017 — Modèle final de la Partie 1 : **E013** (YOLO26s + tous les négatifs), à la place de E004
- **Choisi sur la validation**, nouvelle fusion : meilleure AP50 (0,885), meilleure précision (0,89), moins de fausses alarmes (0,27/image), **3 % de cartes saines en alarme contre 16 %**, rappel égal ou supérieur (dans le bruit).
- Test d'origine (pour information, pas pour le choix) : R50 0,852 contre 0,844 pour E004. Cartes saines DeepPCB en alarme : 0,057 contre 0,094.
- Pour une nouvelle station : adaptation (D015) avec 10 à 50 images annotées.

---
## 2026-11-12 — Mise à jour des analyses, démo, rapports (CPU uniquement)

### E000/E000b — Étude de résolution refaite avec la fusion corrigée (CPU)
- Les anciens résultats sont conservés (`results/resolution_study_oldmerge.json`, `results/figures/p1_resolution_study_oldmerge.png`). Les nouveaux caches de E000b portent le suffixe `_pku_mr0.8`.
- **Recadrages** (R50, photo entière → 640 / tuiles) :
  - 640 px : 0,007 / **0,91** (avant : 0,85) ;
  - 1 024 px : 0,34 / 0,92 ;
  - 1 536 px : 0,73 / 0,90 ;
  - 2 048 px : 0,87 / 0,90 ;
  - photo entière : 0,88 / **0,92** (avant : 0,89).
- **Balayage du facteur de E000b** (R50) : ×0,25 0,75 (avant : 0,53) ; ×0,5 0,92 ; ×1 0,42. Le bogue pénalisait surtout les échelles éloignées de l'échelle d'entraînement, où le modèle émet plus de grandes boîtes peu sûres.
- **Conclusions inchangées :** le tuilage rend le rappel indépendant de la taille de l'image ; le modèle reste lié à l'échelle apparente apprise.
- Figures recalculées : `docs/cours/figures/fig07_resolution_study.png`, `fig20`, `fig21`. Sur PKU test, la 1re tentative manque 95 défauts, dont 61 sont trouvés par les tuiles ; les tuiles en manquent 54, dont 20 trouvés par la 1re tentative.
- `p1_11_compare.py` utilise maintenant la fusion corrigée et inclut E012 et E013 : `results/partie1/ablations_val*.csv` sont régénérés.

### O007 — Seuils par classe : deux classes tombent au plancher
- `scratch` et `foreign_object_conductor` n'atteignent pas 90 % de rappel en validation. Leur seuil tombe donc au plancher de 0,01, avec une précision de 0,54 et 0,40.
- Sur la démo, une image DsPCBSD+ avec 1 défaut affiche 5 alarmes « corps étranger » à 0,01–0,03.
- Remonter le plancher à 0,05 (validation) : rappel −3 points (scratch) et −4 points (FOC), précision +18 et +17 points. Le test donne le même ordre de grandeur.
- **Non modifié** : la règle de l'utilisateur privilégie le rappel. C'est un réglage à décider avec lui (`models/final/pcb_detector_thresholds.json`).

### O008 — L'estimation automatique d'échelle image par image est instable
- Sur 8 images de test par source, le facteur estimé vaut :
  - PKU : 0,49 ou 1,0 (attendu 0,5) ;
  - DeepPCB : de 0,53 à 1,85 (attendu 1,0) ;
  - DsPCBSD+ : de 0,2 à 1,14 (attendu 1,42).
- La médiane sur un lot reste utilisable : c'est la stratégie « calibrée » de PCB-Defect.
- **Consigne de déploiement :** calibrer un facteur par station (médiane sur des images non annotées, puis vérification visuelle) et le passer à la démo avec `--scale <facteur>`. Ne pas utiliser `--scale auto` image par image.

### Démo relancée sur l'ONNX final (E013), `results/demo/`
- PKU 06 (5 défauts), ×0,5 : 8 détections, dont 6 « missing_hole » à ≈ 0,8.
- DsPCBSD+ : 1 vraie alarme, plus 5 alarmes « corps étranger » à 0,01–0,03 (voir O007).
- PCB-Defect sans adaptation : 36 alarmes « corps étranger » ou « rayure », ce qui illustre le problème (3).

### Contrôle des doublons E111 / E112 (`scripts/p2_14_leakage_check.py`, `results/partie2/leakage_solder.json`)
- **E112 (vignettes de joints).** Le split aléatoire stratifié laisse **7,5 % (test) et 8,5 % (val) de copies exactes** d'une vignette d'entraînement. Elles se concentrent dans les classes rares (court-circuit 42, excès 18).
  - Réévaluation sans ces copies (`scripts/p2_14b_solder_cls_test.py`) : test 99,8 % → 99,8 %, moyenne par classe 0,991 → 0,991. Le score n'était pas gonflé.
  - Il ne reste que 4 vignettes « excès de soudure » et 25 « court-circuit » en test.
- **E111 (localisation des joints).** Aucune copie exacte. 40 % des images de test ont une vue quasi identique en entraînement (pHash ≤ 4) : même zone de carte, capturée à un autre moment (`results/partie2/leakage_spots_pairs.jpg`).
  - Test (`scripts/p2_14c_spots_test_near_far.py`) : mAP50 0,863 au total, 0,867 sur les images « proches », 0,859 sur les « éloignées ». Pas d'effet de fuite.
  - ⚠ La validation (0,992) surestime nettement le test (0,863). La validation ne compte qu'une session de capture et le test deux : ces scores dépendent fortement de la carte.
