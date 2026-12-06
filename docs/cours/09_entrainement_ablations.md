# Chapitre 9 — Entraîner, puis tester ce qui aide vraiment (une variable à la fois)

> **D'où l'on vient.** Les données sont prêtes, à la bonne échelle, en tuiles avec des négatifs, et sans fuite (chapitres 6 à 8). On entraîne une **baseline**, puis on change **une seule chose à la fois** pour mesurer l'effet réel de chaque idée. On compare toujours sur la **validation**. Le test reste réservé à la mesure finale.

---

## 9.1 La baseline (E001)

### Pour un enfant de 10 ans
Avant de dire « mes nouvelles chaussures me font courir plus vite », il faut chronométrer ta course avec les anciennes. La baseline, c'est ce premier chronomètre.

### Pour un adulte de 25 ans
**E001** est la référence. Elle utilise YOLO11s (9,4 M de paramètres) pré-entraîné sur COCO, avec les tuiles des trois sources d'entraînement et 15 % de tuiles négatives, pendant 40 époques (arrêt anticipé après 15 époques sans progrès ; budget ramené de 60 à 40 époques pour toutes les expériences, JOURNAL P002). L'optimiseur est SGD (lr 0,01). Les augmentations sont celles d'Ultralytics par défaut, plus les retournements verticaux.

**Résultats sur la validation** (images complètes, notre évaluateur, seuil 0,25, fusion corrigée) :

| Source | Trouvés, bonne boîte (R50) | À peu près (R10) | Alarmes justes | Fausses alarmes / image | Cartes saines en alarme |
|---|---|---|---|---|---|
| DeepPCB | 0,969 | 0,976 | 0,87 | 0,49 | 20 % |
| DsPCBSD+ | 0,748 | 0,817 | 0,86 | 0,25 | — |
| PKU | 0,946 | 0,964 | 0,97 | 0,17 | 0 sur 2 |
| **Ensemble** | **0,852** | **0,893** | **0,88** | **0,31** | **20 %** |

Deux choses à retenir dès la baseline :
- **DsPCBSD+ est la source difficile.** Ses défauts sont les plus petits, et il a 9 types.
- **Une carte saine sur cinq déclenche une alarme.** C'est votre problème (5), qu'on retrouvera en 9.7.

### Quand / Pourquoi / Comment
- **Quand ?** Toujours en premier, et avec la recette la plus standard possible.
- **Pourquoi ?** Sans référence, aucune amélioration n'est mesurable.
- **Comment ?** `scripts/train.py configs/experiments/E001_baseline_yolo11s.yaml`, puis `scripts/p1_05_evaluate.py --exp E001 --split val`.

---

## 9.2 Le bruit d'entraînement : la même recette, trois graines

### Pour un enfant de 10 ans
Si tu cours deux fois le même 100 m, tu ne fais pas exactement le même temps. Pour savoir si tes chaussures t'aident vraiment, il faut que la différence soit plus grande que cette variation naturelle.

### Pour un adulte de 25 ans
L'entraînement dépend du hasard : ordre des images, augmentations tirées, initialisation de la tête. Nous avons relancé la baseline avec les graines 43 et 44 (E010, E011). L'**écart-type** obtenu fixe le seuil en dessous duquel une différence entre deux expériences **ne prouve rien**. Beaucoup d'articles comparent des modèles à 0,3 point près sans jamais mesurer ce bruit.

| Graine | Exp. | R50 | R10 | AP50 « défaut trouvé » | Cartes saines en alarme |
|---|---|---|---|---|---|
| 42 | E001 | 0,852 | 0,893 | 0,858 | 20 % |
| 43 | E010 | 0,858 | 0,897 | 0,854 | 18 % |
| 44 | E011 | 0,863 | 0,904 | 0,863 | 11 % |

L'écart-type vaut **±0,005 à ±0,01** selon la mesure. Retenez la règle : **une différence de moins d'un point entre deux expériences ne prouve rien.** Le taux de cartes saines en alarme varie, lui, de 11 à 20 % avec la seule graine. Sur 214 cartes saines, quelques cartes suffisent à le faire bouger.

---

## 9.3 La taille du modèle : n, s, m (E002, E003)

### Pour un enfant de 10 ans
Un cerveau plus gros peut retenir plus de choses, mais il est plus lent et risque d'apprendre par cœur.

### Pour un adulte de 25 ans
| Modèle | Paramètres | Calculs (GFLOPs) |
|---|---|---|
| YOLO11n | 2,6 M | 6,5 |
| YOLO11s | 9,4 M | 21,5 |
| YOLO11m | 20 M | 68 |

Votre première tentative utilisait YOLO11n. Plus gros, le modèle a plus de capacité, mais il coûte plus cher en CPU à l'inférence, ce qui est l'un de vos objectifs.

| Modèle | Exp. | R50 | R50 des petits défauts (< 32 px) | Fausses alarmes / image |
|---|---|---|---|---|
| YOLO11n | E002 | 0,842 | 0,84 | 0,36 |
| YOLO11s | E001 | 0,852 | 0,85 | 0,31 |
| YOLO11m | E003 | 0,868 | 0,86 | 0,41 |

Passer de n à s gagne un point, de s à m encore un point et demi. Ce gain est à peine au-dessus du bruit, et YOLO11m fait plus de fausses alarmes, surtout sur PKU (1,1 par image contre 0,2). Il a aussi demandé 5 à 6 h d'entraînement, contre 35 à 60 min pour un modèle « s ». Pour ce problème, **la taille du modèle n'est pas le levier**. Les données et l'échelle comptent plus.

---

## 9.4 La génération d'architecture : YOLO26 (E004)

### Pour un adulte de 25 ans
YOLO26 (Ultralytics, 2026) apporte trois changements :
- il est **de bout en bout** : il apprend à ne produire qu'une boîte par objet, donc **sans NMS** ;
- son **assignation tient compte des petites cibles** (STAL) ;
- il supprime la DFL, ce qui allège l'export et le CPU.

Nous gardons le même optimiseur (SGD) que la baseline, pour ne changer qu'une seule variable.

| Modèle | Exp. | AP50 « défaut trouvé » | R50 | Alarmes justes | Fausses alarmes / image |
|---|---|---|---|---|---|
| YOLO11s | E001/E010/E011 | 0,854–0,863 | 0,852–0,863 | 0,86–0,88 | 0,30–0,34 |
| YOLO26s | E004 | **0,870** | 0,858 | 0,88 | 0,30 |

YOLO26s donne le même rappel que YOLO11s. Son AP est légèrement meilleure, et il est plus simple à exporter, puisqu'il n'a pas de NMS. Il devient la base des expériences suivantes (E012, E013) et du modèle final.

---

## 9.5 La tête P2 pour les petits objets (E005)

### Pour un enfant de 10 ans
On ajoute au détecteur une loupe plus fine, qui regarde des carrés de 4 pixels au lieu de 8. Les tout petits défauts ont ainsi plus de cases pour eux.

### Pour un adulte de 25 ans
La tête **P2** ajoute un niveau de détection au **pas de 4 px** (grille 160 × 160 sur une tuile de 640). On l'alimente par une branche supplémentaire qui remonte jusqu'aux caractéristiques P2 du dorsal (`configs/models/yolo11s-p2.yaml`). D'après la figure 4.1, un défaut de 16 × 14 px couvre environ 16 cases en P2 contre 4 en P3. Le coût est de +37 % de calculs (29,8 contre 21,7 GFLOPs) et plus de mémoire. Les poids COCO ne couvrent pas la nouvelle branche, qui part de zéro.

**Prédiction :** si l'hypothèse « les défauts manqués sont surtout les petits » est vraie, P2 doit améliorer **surtout** le rappel des défauts de moins de 16 px, et donc surtout DsPCBSD+.

| | Exp. | R50 petits (< 32 px) | R50 minuscules (< 16 px) | R50 DsPCBSD+ |
|---|---|---|---|---|
| sans P2 | E001/E010/E011 | 0,85–0,86 | 0,43–0,45 | 0,748–0,758 |
| avec P2 | E005 | 0,85 | 0,44 | 0,749 |

**La prédiction ne se vérifie pas.** La tête P2 ne trouve pas plus de défauts minuscules, et elle ajoute des fausses alarmes sur PKU. Une explication probable : les défauts minuscules de DsPCBSD+ font 8 à 16 px, ce qui fait déjà 1 à 4 cases en P3. Ce qui leur manque, c'est du contraste, et les annotations sont floues. Ce n'est pas la finesse de la grille.

---

## 9.6 Les augmentations photométriques (E006)

### Pour un enfant de 10 ans
On montre au modèle les mêmes défauts sur des cartes de toutes les couleurs, sous une lumière plus forte ou plus faible, un peu floues ou un peu granuleuses. Il apprend que la couleur et la lumière ne changent rien au défaut.

### Pour un adulte de 25 ans
Le préréglage `pcb_photometric` (`src/pcbdet/train/augment.py`) combine plusieurs familles de transformations :
- **couleur du vernis et du cuivre** : rotation de teinte complète (`hsv_h = 0,5`), permutation des canaux, passage en niveaux de gris ;
- **éclairage** : luminosité et contraste, gamma, CLAHE, ombres ;
- **optique et capteur** : flou gaussien, flou de bougé, défocalisation, bruit, artefacts JPEG.

**Prédiction :** cela doit surtout aider à **généraliser** vers une autre source (LOSO, PCB-Defect, avec son cuivre brossé sur fond jaune), un peu moins sur la validation de sources déjà vues.

| | Exp. | R50 validation | Fausses alarmes / image | PCB-Defect sans adaptation |
|---|---|---|---|---|
| augmentations par défaut | E004 (YOLO26s) | 0,858 | 0,30 | R50 0,02, 9,3 fausses alarmes / image |
| photométrie forte | E006 (YOLO11s) | 0,844 | 0,37 | R10 0,065, 2,1 fausses alarmes / image |
| photométrie forte | E012 (YOLO26s) | 0,848 | 0,31 | R50 0,06, 1,3 fausses alarmes / image |

Sur les sources vues, c'est neutre ou légèrement négatif. Sur une source inconnue, le modèle devient **plus prudent** (4 à 7 fois moins de fausses alarmes), mais il ne **reconnaît pas plus de défauts**. La prédiction n'est donc vérifiée qu'à moitié. Et quand on adapte ensuite le modèle à la nouvelle station (chapitre 10), partir de E012 ne donne aucun avantage. Changer les couleurs ne suffit pas à combler un vrai changement de domaine.

---

## 9.7 La part de négatifs (E007, E008) : votre hypothèse (5)

### Pour un enfant de 10 ans
Si on ne te montre que des photos **avec** des défauts, tu finis par voir des défauts partout. Il faut aussi te montrer des cartes parfaites, en te disant « ici, il n'y a rien ».

### Pour un adulte de 25 ans
On compare 0 % de tuiles négatives (E007), 15 % (la baseline) et toutes celles disponibles, soit ≈ 27 % (E008). On mesure surtout les **fausses alarmes par image** et le taux de **cartes saines signalées à tort**, sur les modèles de DeepPCB et les photos de référence de PKU.

| Négatifs | Exp. | R50 | Fausses alarmes / image | Cartes saines en alarme |
|---|---|---|---|---|
| 0 % | E007 | 0,858 | 0,51 | **61 %** |
| 15 % (baseline) | E001 | 0,852 | 0,31 | 20 % |
| tous (≈ 27 %) | E008 | 0,865 | 0,33 | **7 %** |
| tous, avec YOLO26s | E013 | 0,867 | **0,27** | **3 %** |

**C'est le résultat le plus net de toutes les ablations.** Sans cartes saines à l'entraînement, 6 cartes saines sur 10 déclenchent une alarme. Avec toutes, il n'y en a plus que 3 à 7 sur 100. Et cela ne coûte **aucun** défaut trouvé. Votre hypothèse (5) est confirmée : le modèle n'avait jamais appris à quoi ressemble « rien ».

---

## 9.8 Un détecteur transformer : RT-DETR (E009)

### Pour un adulte de 25 ans
RT-DETR-l (32 M de paramètres) utilise sa recette d'origine : AdamW avec lr 1e-4, et des lots de 8 à cause des 8 Go du GPU. Le reste est identique : mêmes données, mêmes 40 époques, même évaluation. C'est la seule ablation où l'optimiseur change. Il **fait partie** de la variable « architecture », car un transformer entraîné en SGD à lr 0,01 diverge.

| | Exp. | R50 | R10 | R50 minuscules | Alarmes justes | Fausses alarmes / image |
|---|---|---|---|---|---|---|
| YOLO26s | E004 | 0,858 | 0,896 | 0,43 | 0,88 | 0,30 |
| RT-DETR-l | E009 | **0,904** | **0,965** | **0,72** | 0,73 | 0,84 |

RT-DETR trouve le plus de défauts, et de loin les minuscules. En échange, il fait près de 3 fois plus de fausses alarmes. Il a aussi coûté 5 à 6 h d'entraînement, contre 35 à 60 min pour YOLO26s, et il est plus lourd sur CPU.

**Attention à l'histoire de ce chiffre.** Lors de la première évaluation, RT-DETR semblait « s'effondrer » sur PKU (AP50 0,13). C'était un bogue de **notre** fusion des tuiles (chapitre 11). Corrigé, il passe à 0,97. Sans ce bogue, la conclusion aurait été inverse.

---

## 9.9 Le bilan des ablations et le modèle retenu

Validation, toutes sources, fusion corrigée :

| Exp. | Variante | AP50 | R50 | R10 | Alarmes justes | Fausses alarmes / image | R50 minuscules | Cartes saines en alarme |
|---|---|---|---|---|---|---|---|---|
| E001/E010/E011 | YOLO11s (3 graines) | 0,854–0,863 | 0,852–0,863 | 0,893–0,904 | 0,86–0,88 | 0,30–0,34 | 0,43–0,45 | 11–20 % |
| E002 | YOLO11n | 0,848 | 0,842 | 0,882 | 0,86 | 0,36 | 0,43 | 18 % |
| E003 | YOLO11m | 0,848 | 0,868 | 0,906 | 0,84 | 0,41 | 0,46 | 20 % |
| E004 | YOLO26s | 0,870 | 0,858 | 0,896 | 0,88 | 0,30 | 0,43 | 16 % |
| E005 | tête P2 | 0,864 | 0,856 | 0,892 | 0,86 | 0,35 | 0,44 | 17 % |
| E006 | photométrie | 0,854 | 0,844 | 0,886 | 0,85 | 0,37 | 0,47 | 17 % |
| E007 | 0 négatif | 0,821 | 0,858 | 0,905 | 0,81 | 0,51 | 0,43 | 61 % |
| E008 | tous négatifs | 0,861 | 0,865 | 0,906 | 0,87 | 0,33 | 0,45 | 7 % |
| E009 | RT-DETR-l | 0,882 | **0,904** | **0,965** | 0,73 | 0,84 | **0,72** | 13 % |
| E012 | YOLO26s + photométrie | 0,868 | 0,848 | 0,890 | 0,88 | 0,31 | 0,44 | 18 % |
| **E013** | **YOLO26s + tous négatifs** | **0,885** | 0,867 | 0,905 | **0,89** | **0,27** | 0,47 | **3 %** |

**Décision (JOURNAL D017) : E013**, c'est-à-dire YOLO26s entraîné avec toutes les cartes saines. Il a la meilleure AP, la meilleure précision, le moins de fausses alarmes et 3 % de cartes saines en alarme. Son rappel est au niveau des meilleurs YOLO.

Sur le test (cartes jamais vues), il trouve 85,2 % des défauts avec une bonne boîte et fait 0,29 fausse alarme par image (détails par source, taille et classe dans `results/rapport_partie1.md`).

**RT-DETR reste une option « haut rappel »**, si une fausse alarme coûte peu et un défaut manqué beaucoup.

**Ce qu'on retient des ablations :** une seule idée a vraiment compté, montrer au modèle des cartes saines. La taille, la tête P2 et les couleurs restent dans le bruit. C'est fréquent en vision industrielle : **les données battent l'architecture.**

## Lien avec la suite
Les ablations disent ce qui marche sur la **validation**, avec des cartes inédites mais des **sources déjà vues**. Votre problème (3) porte sur les cartes d'**un autre type**. Il faut donc des tests plus durs : retirer une source entière (leave-one-source-out), puis le test final sur PCB-Defect. Il faut aussi regarder les **erreurs** une à une. Chapitre 10.
