# Rapport — Partie 1 : détection de défauts sur PCB nus

*Date : 12 novembre 2026. Modèle final : E013 (YOLO26s, tuiles 640 px, toutes les cartes saines), exporté en ONNX dans `models/final/`.*
*Le détail de chaque décision est dans `docs/JOURNAL.md` (identifiants D, O, E, P cités entre parenthèses).*

---

## 0. Résumé

| Problème signalé au départ | Diagnostic | Ce qui a été fait | Résultat (test, cartes jamais vues) | Statut |
|---|---|---|---|---|
| (1) La taille de l'image change les détections | Le modèle ne marche qu'à l'échelle apparente où il a appris. Réduire une photo entière à 640 px change la taille des défauts. | Échelle normalisée par source, puis découpage en tuiles de 640 px | Même rappel quelle que soit la taille de l'image donnée (§ 4) | ✅ résolu |
| (2) Qualité des données | PKU = défauts collés sur une seule photo par carte ; DeepPCB mal découpé ; DsPCBSD+ sans identifiant de carte | Audit, taxonomie unifiée à 11 classes, nettoyage, découpage par carte sans fuite | 0 quasi-doublon entre entraînement et test | ✅ traité (limites en § 8) |
| (3) Pas de généralisation | Écart de domaine (caméra, éclairage, type de carte). Aucune astuce d'entraînement ne le comble. | Procédure d'adaptation : quelques images annotées de la nouvelle station | 0 image : 2 % ; 10 images : 71 % ; 53 images : 84 % des défauts trouvés | ✅ avec adaptation |
| (4) Défauts manqués | Échelle, défauts minuscules, et un bogue de fusion des tuiles | Tuiles, seuils par classe orientés rappel, fusion corrigée | 85 % trouvés avec une bonne boîte, 90 % à peu près au bon endroit | 🟡 sauf défauts < 16 px (50 %) |
| (5) Fausses alarmes | Pas de cartes saines à l'entraînement ; photos PKU dupliquées | Toutes les cartes saines à l'entraînement | 0,29 fausse alarme par image ; 6 % de cartes saines en alarme | ✅ |

**En une phrase :** sur les sources connues, le pipeline final trouve 85 défauts sur 100 avec une boîte correcte, pour moins d'une fausse alarme toutes les trois images. Sur une station inconnue, il faut d'abord l'adapter avec 10 à 50 images annotées.

---

## 1. Données

Quatre jeux de cartes nues, tous vérifiés (O001, O003).

| Source | Images | Défauts | Rôle | Particularité découverte à l'audit |
|---|---|---|---|---|
| DsPCBSD+ | 10 259 recadrages de 226 px | 20 276 | entraînement | défauts minuscules (médiane 20 px) ; pas d'identifiant de carte ; aucune image saine |
| PKU-Market-PCB | 693 photos (10 cartes) | ≈ 2 950 | entraînement | toutes les photos d'une carte sont **la même photo** avec des défauts collés numériquement (E050) |
| DeepPCB | 1 500 paires binarisées | ≈ 10 000 | entraînement | split officiel non groupé par carte |
| PCB-Defect | 230 scans (22 dessins) | 1 704 | test externe, puis adaptation | une classe inconnue (« pastille manquante ») ; cartes artisanales |

**Taxonomie (D004) :** 11 classes. Les 5 types communs (piste coupée, court-circuit, morsure, éperon, cuivre en trop) sont présents partout. Les autres sont propres à une source et ne sont évalués que là où ils sont annotés.

**Découpage sans fuite (D007) :** PKU par carte (test : cartes 06 et 11), DeepPCB par groupe, DsPCBSD+ par grappe de hash perceptuel. Contrôle : 0 groupe et 0 quasi-doublon à cheval sur deux splits (`results/audit/leakage.json`).

---

## 2. Le pipeline

1. **Échelle (D006).** L'image est redimensionnée pour que les pistes fassent environ 12 px de large et les défauts environ 30 px : ×1,42 pour DsPCBSD+, ×0,5 pour PKU, ×1 pour DeepPCB. Pour une nouvelle station, le facteur est calibré une fois : c'est la médiane des estimations faites sur des images non annotées, à partir de la largeur des pistes. L'estimation image par image est trop instable pour servir telle quelle (§ 8).
2. **Tuiles (D008).** 640 px, 20 % de recouvrement. Le réseau voit toujours les défauts à la même taille, quelle que soit la taille de la photo.
3. **Détecteur.** YOLO26s, entraîné avec toutes les cartes saines disponibles comme exemples négatifs.
4. **Fusion des tuiles (D016).** Un défaut à cheval sur deux tuiles est vu deux fois. On garde la boîte la plus sûre. Les deux boîtes sont réunies seulement si la seconde a au moins 80 % du score de la première.
5. **Seuils par classe.** Pour chaque classe, on prend le seuil le plus haut qui garde 90 % de rappel en validation (« défaut trouvé »).
6. **Export ONNX** : même AP que PyTorch (0,8956 contre 0,8956). Sur CPU (Ryzen 7 2700), 0,1 s par tuile, soit 0,65 s pour une photo PKU de 3 000 px.

Démo : `scripts/demo.py image.jpg [--scale auto|<facteur>]`. Exemples dans `results/demo/`.

---

## 3. Résultats sur le test interne (modèle final E013)

Cartes jamais vues des trois sources d'entraînement, images complètes, seuil 0,25. « Trouvés, bonne boîte » = IoU ≥ 0,5 ; « à peu près » = IoU ≥ 0,1.

### 3.1 Par source

| Source | Défauts | Trouvés, bonne boîte | À peu près | Alarmes justes | Fausses alarmes / image | Cartes saines en alarme |
|---|---|---|---|---|---|---|
| DeepPCB | 1 834 | 97,3 % | 97,9 % | 90,5 % | 0,31 | 5,7 % (17 / 299) |
| DsPCBSD+ | 4 032 | 78,0 % | 84,3 % | 86,9 % | 0,23 | — (aucune) |
| PKU | 610 | 96,6 % | 98,9 % | 79,1 % | 1,27 | 1 / 2 |
| **Ensemble** | **6 476** | **85,2 %** | **89,5 %** | **87,1 %** | **0,29** | **6,0 % (18 / 301)** |

Au niveau de l'image : 99,2 % des cartes défectueuses ont au moins une alarme juste.

### 3.2 Par taille de défaut (taille apparente dans le réseau)

| Taille | Défauts | Trouvés, bonne boîte | À peu près |
|---|---|---|---|
| minuscules (< 16 px) | 647 | **50,1 %** | 62,9 % |
| petits (16–32 px) | 2 413 | 86,7 % | 91,0 % |
| moyens (32–64 px) | 2 787 | 92,7 % | 95,4 % |
| grands (≥ 64 px) | 629 | 82,8 % | 92,4 % |

Les défauts minuscules sont presque tous dans DsPCBSD+. C'est la principale source de défauts manqués (problème 4).

### 3.3 Par classe (trouvés, bonne boîte)

| Classe | DeepPCB | DsPCBSD+ | PKU | Ensemble |
|---|---|---|---|---|
| piste coupée | 97,8 % | 86,8 % | 94,1 % | 92,7 % |
| court-circuit | 89,3 % | 86,9 % | 93,4 % | 89,3 % |
| morsure | 98,8 % | 71,3 % | 100 % | 84,0 % |
| éperon | 97,9 % | 67,1 % | 98,0 % | **76,3 %** |
| cuivre en trop | 98,1 % | 78,9 % | 97,0 % | 89,1 % |
| trou d'épingle | 99,7 % | | | |
| trou manquant | | | 95,0 % | |
| trou décentré | | 97,2 % | | |
| rayure | | 64,1 % | | |
| corps étranger sur cuivre | | 62,4 % | | |
| corps étranger sur substrat | | 82,0 % | | |

Les classes faibles sont toutes dans DsPCBSD+ : éperon, rayure, corps étranger sur cuivre. Ce sont aussi les défauts les plus petits ou les plus mal délimités.

---

## 4. Le problème (1) : la taille de l'image

Étude sur les cartes PKU de test (`scripts/p1_06_resolution_study.py`, `results/figures/p1_resolution_study.png`). Deux modèles de même taille (YOLO11n) sont comparés. Le premier reproduit la 1re tentative (photo entière réduite à 640 px). Le second utilise des tuiles à échelle fixe.

**Mêmes défauts, image plus ou moins grande** (recadrages autour des défauts, rappel IoU ≥ 0,5) :

| Taille de l'image donnée | Photo entière → 640 px (1re tentative) | Tuiles à échelle fixe |
|---|---|---|
| 640 px | **0,007** | 0,91 |
| 1 024 px | 0,34 | 0,92 |
| 1 536 px | 0,73 | 0,90 |
| 2 048 px | 0,87 | 0,90 |
| photo entière (≈ 3 000 px) | 0,88 | 0,92 |

Ces chiffres sont recalculés avec la fusion corrigée. Le pipeline tuilé y gagne 2 à 5 points ; la 1re tentative, qui ne découpe pas en tuiles, n'est pas concernée.

**Changer la taille d'entrée du modèle « image entière »** fait chuter son rappel de 0,875 (640 px, sa taille d'entraînement) à 0,06 (2 560 px). Le modèle tuilé se comporte de même si on change son facteur d'échelle : 0,92 à ×0,5, sa valeur d'entraînement, mais 0,75 à ×0,25 et 0,42 à ×1. **Un détecteur ne fonctionne qu'à l'échelle apparente où il a appris.** Le pipeline tuilé fixe cette échelle, donc il est insensible à la taille de la photo. Le facteur d'échelle, lui, doit être connu ou estimé (§ 2).

---

## 5. Comparaison avec la 1re tentative

Mêmes photos PKU de test (cartes 06 et 11).

| | 1re tentative (E000) | Pipeline final (E013) |
|---|---|---|
| Défauts trouvés (bonne boîte) | 87,5 % | **96,6 %** |
| Alarmes justes | 43 % | **79 %** |
| Fausses alarmes par photo | 5,8 | **1,27** |
| Cartes saines en alarme | 2 / 2 | 1 / 2 |

Les fausses alarmes de PKU sont gonflées par la duplication : toutes les photos d'une carte sont la même photo, donc une erreur systématique se répète ≈ 60 fois (E000, suite).

---

## 6. Ablations (validation)

Toutes les variantes ont été comparées sur la validation, jamais sur le test. Une seule variable change à chaque fois. Le bruit entre graines vaut ±0,007 en rappel.

| Exp. | Variante | AP50 | Trouvés, bonne boîte | Fausses alarmes / image | Minuscules | Cartes saines en alarme |
|---|---|---|---|---|---|---|
| E001/E010/E011 | YOLO11s, 3 graines | 0,854–0,863 | 0,852–0,863 | 0,30–0,34 | 0,43–0,45 | 11–20 % |
| E002 | YOLO11n | 0,848 | 0,842 | 0,36 | 0,43 | 18 % |
| E003 | YOLO11m | 0,848 | 0,868 | 0,41 | 0,46 | 20 % |
| E004 | YOLO26s | 0,870 | 0,858 | 0,30 | 0,43 | 16 % |
| E005 | tête P2 (petits objets) | 0,864 | 0,856 | 0,35 | 0,44 | 17 % |
| E006 | fortes variations de couleur | 0,854 | 0,844 | 0,37 | 0,47 | 17 % |
| E007 | aucune carte saine | 0,821 | 0,858 | 0,51 | 0,43 | **61 %** |
| E008 | toutes les cartes saines | 0,861 | 0,865 | 0,33 | 0,45 | **7 %** |
| E009 | RT-DETR-l | 0,882 | **0,904** | 0,84 | **0,72** | 13 % |
| E012 | YOLO26s + couleurs | 0,868 | 0,848 | 0,31 | 0,44 | 18 % |
| **E013** | **YOLO26s + toutes les cartes saines** | **0,885** | 0,867 | **0,27** | 0,47 | **3 %** |

**Ce qu'il faut retenir :**
- **Les cartes saines à l'entraînement sont le levier principal** contre les fausses alarmes : sans elles, 61 % des cartes saines déclenchent une alarme ; avec toutes, 3 à 7 %.
- La taille du modèle, la tête P2 et les variations de couleur restent dans le bruit des graines.
- **RT-DETR** trouve le plus de défauts, surtout les minuscules (72 % contre 47 %). Mais il fait près de 3 fois plus de fausses alarmes et coûte 5 fois plus cher à entraîner. C'est une option de « mode haut rappel », à condition de mesurer d'abord sa vitesse sur CPU.

### Le bogue de fusion (P005, D016)

La fusion des tuiles réunissait une petite boîte juste avec une grande boîte de confiance quasi nulle, et gardait le bon score. Résultat : des boîtes trop grandes, comptées comme fausses. Corrigée, elle fait passer, en validation (E004) :
- les défauts trouvés avec une bonne boîte de 74 à 86 % ;
- les fausses alarmes de 0,59 à 0,30 par image ;
- DsPCBSD+ de 54 à 75 %.

Les « boîtes d'annotation lâches » de DsPCBSD+ et l'« effondrement » de RT-DETR venaient de là. Toutes les expériences ont été réévaluées. Le classement des ablations n'a pas changé, sauf pour RT-DETR.

**Leçon :** un score bas ne dit pas pourquoi il est bas. C'est en regardant les boîtes prédites que le bogue est apparu.

---

## 7. Le problème (3) : une nouvelle station

### 7.1 Sans adaptation, le modèle échoue

- **Une source retirée de l'entraînement, puis testée** (LOSO, E020–E022, nouvelle fusion, « à peu près ») : DeepPCB 25 %, PKU 10 % avec 117 fausses alarmes par image, DsPCBSD+ 9 %. Ces mêmes sources donnent 84 à 99 % quand elles sont vues à l'entraînement.
- **PCB-Defect** (protocole fixé à l'avance, D010), 230 images, E004. Défauts trouvés « à peu près » / fausses alarmes par image, selon la stratégie d'échelle :

  | Stratégie | Trouvés | Fausses alarmes / image |
  |---|---|---|
  | aucune mise à l'échelle | 33 % | 43 |
  | estimation automatique par image | 28 % | 34 |
  | **calibrée (stratégie déclarée)** | **8 %** | **8,2** |
  | plusieurs échelles | 20 % | 24 |
  | échelle idéale (« oracle », utilise les labels) | 4 % | 4,3 |
  | photo entière à 640 px (1re tentative) | 2 % | 0,7 |

  Les stratégies qui « trouvent » le plus le font en couvrant la carte de boîtes. Même à l'échelle idéale, le modèle ne reconnaît pas les défauts : il produit des boîtes environ 5 fois trop grandes.
- **Des variations de couleur fortes à l'entraînement** (E006, E012) rendent le modèle plus prudent (1 à 2 fausses alarmes par image au lieu de 8 à 9) sans lui faire trouver plus de défauts (O006).

**Conclusion :** c'est un écart de domaine. Changer de caméra, d'éclairage, de procédé de fabrication ou de type de carte suffit à faire échouer un détecteur supervisé.

### 7.2 Avec adaptation : la solution retenue (D015)

Protocole fixé avant les résultats :
- PCB-Defect est découpé **par dessin de circuit** : 5 dessins pour l'adaptation (53 images), 1 pour choisir l'époque, 16 pour le test (161 images).
- On réentraîne brièvement le modèle sur quelques images annotées, mélangées avec autant de tuiles d'origine pour limiter l'oubli.
- Les chiffres portent sur les 5 types connus (1 025 défauts). « Pastille manquante », jamais appris, est traité à part.

| Images annotées | Trouvés, bonne boîte | À peu près | Alarmes justes | Fausses alarmes / image | Perte sur les anciennes sources |
|---|---|---|---|---|---|
| 0 | 2 % | 7 % | 2 % | 9,3 | — |
| 5 | 60 % | 70 % | 51 % | 3,6 | −5,5 points |
| 10 (3 graines) | 70–72 % | 80–81 % | 73–77 % | 1,4–1,7 | −3,5 à −4,4 |
| 25 | 79 % | 87 % | 80 % | 1,3 | −1,4 |
| 53 (3 graines) | 84–85 % | 89–91 % | 82–85 % | 1,0–1,2 | −2,0 à −3,6 |

Ventilations pour 53 images (E031) :
- **par classe** : court-circuit 92 %, piste coupée 91 %, cuivre en trop 93 %, éperon 85 %, morsure 68 % ;
- **par taille** : petits 71 %, moyens 71 %, grands 77 %. Il n'y a que 7 défauts minuscules, trop peu pour conclure ;
- **par dessin de circuit** : de 57 à 82 %, médiane 71 % (« pastille manquante » comprise). Aucun dessin n'échoue.

**Critère fixé à l'avance :**
- « ≥ 50 % trouvés avec une bonne boîte et ≤ 2 fausses alarmes par image » : **atteint dès 10 images** ;
- « perte ≤ 3 points sur les anciennes sources » : **partiellement atteint**. La perte vient surtout de DsPCBSD+.

**En pratique :**
- on garde **un modèle adapté par station** ;
- on annote 10 images au démarrage pour un premier usage, puis 25 à 50 pour revenir au niveau nominal ;
- « pastille manquante » n'est pas détectée (1 à 5 %) : une nouvelle classe demande ses propres annotations ;
- partir d'un modèle entraîné avec de fortes variations de couleur (E012) n'aide pas l'adaptation : 65 % contre 70–72 % à 10 images.

---

## 8. Limites connues

1. **Défauts minuscules** (< 16 px, surtout DsPCBSD+) : 50 % trouvés avec une bonne boîte. RT-DETR fait mieux (72 % en validation), au prix de 3 fois plus de fausses alarmes.
2. **Rayure et corps étranger sur cuivre** : 90 % de rappel inatteignable en validation. Leur seuil tombe donc au plancher de 0,01, et leurs alarmes ne sont justes qu'à 54 % et 40 %. Remonter ce seuil à 0,05 coûterait 3 à 4 points de rappel et ferait gagner 17 points de précision. C'est un réglage à décider selon le coût d'un défaut manqué (`models/final/pcb_detector_thresholds.json`).
3. **Test DsPCBSD+** : sans identifiant de carte, le test mesure des *zones* jamais vues, pas forcément des *cartes* jamais vues (D007).
4. **PKU** : les défauts sont synthétiques et il n'y a que 2 cartes de test. Les scores PKU sont optimistes, et les taux sur 2 cartes saines ne veulent rien dire.
5. **Modèles adaptés** : ils partent de E004, l'ancien modèle final. E013 a le même point zéro (2 %). Les adapter depuis E013 devrait donner des chiffres équivalents, mais cela n'a pas été mesuré.
6. **Estimation automatique de l'échelle, image par image : peu fiable.** Sur 8 photos PKU de test, elle donne tantôt ×0,49 (correct), tantôt ×1,0. Sur DeepPCB, elle va de ×0,53 à ×1,85 au lieu de ×1. Le facteur de déploiement doit donc être **calibré une fois par station** : médiane sur des images non annotées, puis vérification visuelle. C'est ce que fait la stratégie « calibrée ». Dans la démo, passer `--scale <facteur>` plutôt que `--scale auto`.

---

## 9. Reproduire

```
./.venv/Scripts/python.exe -I scripts/p1_05_evaluate.py --exp E013 --split test           # test interne
./.venv/Scripts/python.exe -I scripts/p1_11_compare.py                                     # tableau des ablations
./.venv/Scripts/python.exe -I scripts/p1_10_test_pcbdefect.py --exp E031 --strategies calibrated --subset test_images
./.venv/Scripts/python.exe -I scripts/p1_06_resolution_study.py                            # étude de résolution
./.venv/Scripts/python.exe -I scripts/demo.py image.jpg --scale auto                       # démo CPU (ONNX)
```

Fichiers de résultats : `results/experiments/<exp>/eval/*_mr0.8*.csv`, `results/partie1/ablations_val_long.csv`, `results/partie1/adaptation_pcbdefect_shared.csv`, `results/partie1/merge_diagnostic/`.
