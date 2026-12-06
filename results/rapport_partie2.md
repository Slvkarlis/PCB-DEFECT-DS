# Rapport — Partie 2 : cartes assemblées (PCBA)

*Date : 12 novembre 2026. Détails et décisions dans `docs/JOURNAL.md` (O004, O005, D011, D012, E100–E120).*

---

## 0. Résumé

On compare trois façons de trouver un défaut sur une carte assemblée :
- **par anomalie** : PatchCore apprend uniquement sur des cartes normales ;
- **en supervisé** : YOLO-seg apprend sur des défauts annotés ;
- **par comparaison à une carte de référence**.

Les mesures portent sur VisA (pcb1 à pcb4), avec un protocole commun fixé à l'avance.

| Méthode | Tri des cartes (I-AUROC) | Anomalies trouvées | Cartes normales en alarme |
|---|---|---|---|
| Anomalie seule (PatchCore 512 px) | 0,987 | 88,8 % | **4,5 %** |
| Supervisé seul (YOLO11s-seg) | 0,984 | **97,4 %** | 15,5 % |
| Référence seule | 0,796 | 94,5 % | 69 % |
| **Anomalie + supervisé (moyenne des scores)** | **0,997** | **95,4 %** | **7,5 %** |

*Moitié B du test VisA, 196 anomalies et 200 cartes normales. Rien n'a été réglé sur cette moitié. Seuil réglé sur la moitié A pour viser 95 % de rappel.*

**Recommandation :** combiner PatchCore et le supervisé. PatchCore n'a besoin que de cartes normales, donc il peut être mis en service dès le premier jour sur une nouvelle carte. Le supervisé s'ajoute quand on a quelques dizaines de défauts annotés. La comparaison à une référence n'est pas utilisable seule sur des photos réelles : elle déclenche une alarme sur 69 % des cartes normales.

---

## 1. Données

| Jeu | Contenu | Usage |
|---|---|---|
| VisA pcb1–pcb4 (CC BY 4.0) | ≈ 900 cartes normales d'entraînement par catégorie ; test ≈ 100 normales + 100 anomalies, avec masques au pixel | comparaison principale |
| spotsDatasets (GitHub) | 1 095 images AOI, 5 367 boîtes de joints de soudure | localisation des joints (E111) |
| solder-joint-dataset (GitHub) | 3 389 vignettes de joints, 5 classes | classification des joints (E112) |

Les jeux PCBA plus riches cités au départ ne sont pas accessibles sans compte : SolDef_AI, PCB-AoI, Real-IAD et le jeu IEEE DataPort (O004). Avec une clé Kaggle, SolDef_AI pourrait être ajouté au même pipeline.

**Défauts minuscules (O005).** Sur VisA, la zone d'un défaut couvre 0,2 à 0,9 % de l'image, soit 19 à 29 px de côté en médiane. À 256 px, l'entrée habituelle de PatchCore, un tel défaut fait moins d'une case de la grille de caractéristiques. C'est le même problème de résolution qu'en Partie 1, d'où l'essai à 512 px.

---

## 2. Protocole commun (D011)

- Le test officiel de chaque catégorie est coupé en deux moitiés, stratifiées par type d'anomalie.
  - **Moitié A** : entraînement du supervisé, choix des seuils, apprentissage de la fusion.
  - **Moitié B** : comparaison finale. Rien n'y est réglé.
- Les méthodes non supervisées n'apprennent que sur les cartes normales d'entraînement.
- **Correction d'un biais :** le supervisé a appris sur 80 % de la moitié A, donc ses scores y sont flatteurs. Seuils et poids de fusion sont réglés uniquement sur les 82 images de A qu'il n'a pas vues.

---

## 3. Résultats par méthode

### 3.1 Anomalie (sans aucun défaut annoté)

| Exp. | Méthode | I-AUROC moyen (test officiel) | Localisation (PRO) |
|---|---|---|---|
| E100 | PatchCore, 256 px | 0,964 | 0,89 |
| E102 | DINOv2-S + plus proches voisins, 448 px | 0,965 | 0,87 |
| **E101** | **PatchCore, 512 px** | **0,989** | **0,939** |

Par catégorie (E101) : pcb1 0,990, pcb2 0,980, pcb3 0,987, pcb4 0,998.

Doubler la résolution est le seul réglage qui compte. C'est la même leçon qu'en Partie 1.

### 3.2 Supervisé

- **E110, YOLO11s-seg sur VisA** : I-AUROC 0,984 sur la moitié B, localisation (PRO) 0,72. Il trouve plus d'anomalies que PatchCore, mais il délimite moins bien leur forme et déclenche plus d'alarmes sur les cartes normales.
- **E111, localisation des joints de soudure** : 0,99 en validation, mais **0,86 en test**, avec un rappel de 0,98 et une précision de 0,83. La validation ne contient qu'une session de capture et le test deux : ces scores dépendent fortement de la carte.
- **E112, classification des joints** (5 classes) : 99,8 % de bonnes réponses en test, et 99,1 % en moyenne par classe.

**Contrôle des doublons** (`scripts/p2_14_leakage_check.py`, `results/partie2/leakage_solder.json`) :
- **E112** : 7,5 % des vignettes de test sont des copies exactes au pixel près d'une vignette d'entraînement. Elles se concentrent dans les classes rares (court-circuit, excès de soudure). Une fois ces copies retirées, le score ne bouge pas (99,8 %) ; les classes rares ne comptent plus que 4 à 25 exemples en test.
- **E111** : aucune copie exacte. En revanche, 40 % des images de test montrent la même zone de carte qu'une image d'entraînement, capturée à un autre moment. Les scores sont pourtant identiques sur ces images et sur les autres (mAP50 0,87 contre 0,86) : ces quasi-doublons ne gonflent pas le résultat.

### 3.3 Référence (E120)

On recale la carte sur une carte normale de référence, puis on calcule la différence.

| | pcb1 | pcb2 | pcb3 | pcb4 | moyenne |
|---|---|---|---|---|---|
| I-AUROC | 0,78 | 0,91 | 0,69 | 0,87 | 0,81 |

Le recalage est bon : corrélation médiane de 0,89 à 0,94. Mais les variations normales de reflets, de couleur et de position fine des composants produisent de fortes différences. Contrairement à PKU en Partie 1, il n'existe pas de photo de référence identique au pixel près.

**Contrôles de composants sur pcb4**, avec des zones dessinées à la main :
- composant manquant : 30 sur 30 ;
- composant décalé : 28 sur 30 ;
- 29 cartes saines sur 30 sans fausse alarme ;
- composant tourné : 28 fois sur 30 en anomalie, mais seulement 4 fois sur 30 classé « inversé ».

Utile comme règle métier ciblée, pas comme détecteur général.

---

## 4. Fusion (moitié B)

| Combinaison | I-AUROC | Anomalies trouvées | Cartes normales en alarme |
|---|---|---|---|
| Anomalie + supervisé (moyenne) | **0,997** | 95,4 % | 7,5 % |
| Les trois (moyenne) | 0,997 | 95,9 % | 8,5 % |
| Régression logistique | 0,997 | 94,4 % | 6,5 % |
| Les trois, alarme si l'une sonne | — | 100 % | 71 % |

**Par catégorie** (anomalie + supervisé), anomalies trouvées et cartes normales en alarme :
- pcb1 : 92 % et 0 % ;
- pcb2 : 98 % et 16 % ;
- pcb3 : 92 % et 0 % ;
- pcb4 : 100 % et 14 %.

**Par type d'anomalie**, sur les 4 catégories réunies :

| Type | Nombre | Anomalie seule | Supervisé seul | Anomalie + supervisé |
|---|---|---|---|---|
| fondu | 76 | 87 % | 99 % | 96 % |
| manquant | 44 | 80 % | 91 % | **86 %** |
| rayure | 39 | 87 % | 97 % | 95 % |
| patte tordue | 24 | 96 % | 100 % | 100 % |
| saleté | 21 | 100 % | 100 % | 100 % |
| en trop | 15 | 100 % | 100 % | 100 % |
| endommagé, brûlé, mal placé | 20 | 100 % | 100 % | 100 % |

**Complémentarité :** chaque anomalie de la moitié B est trouvée par au moins une méthode. « Composant manquant » reste le type le plus difficile, parce qu'une absence ne produit qu'un faible signal visuel.

---

## 5. Limites

1. **VisA est un jeu de laboratoire** : 4 types de cartes, éclairage contrôlé, anomalies souvent créées à la main. Sur une vraie ligne, l'écart de domaine vu en Partie 1 s'appliquera aussi au supervisé. PatchCore, lui, se réentraîne sur quelques centaines de cartes normales de la station.
2. **Moitié B petite** : environ 50 anomalies et 50 normales par catégorie. Un point de pourcentage, c'est une carte. Les différences de moins de 2 à 3 points ne sont pas significatives.
3. **Soudure** : les jeux ouverts sont de petite taille et viennent de très peu de cartes (E111 : 2 sessions de capture en test). Pas de licence : usage recherche uniquement.
4. **Classification des types** : seul le supervisé nomme le type d'anomalie. PatchCore dit seulement « anormal, ici ».

---

## 6. Reproduire

```
./.venv/Scripts/python.exe -I scripts/p2_10_anomaly.py          # PatchCore / DINOv2 (E100–E102)
./.venv/Scripts/python.exe -I scripts/p2_11_supervised_visa_eval.py
./.venv/Scripts/python.exe -I scripts/p2_12_reference_visa.py   # référence (E120)
./.venv/Scripts/python.exe -I scripts/p2_13_fusion.py           # fusion, moitié B
./.venv/Scripts/python.exe -I scripts/p2_14_leakage_check.py    # contrôle des doublons E111/E112
```

Résultats : `results/partie2/fusion_E101*.csv`, `results/partie2/E111_test_near_far.csv`, `results/partie2/E112_test_dedup.csv`.
