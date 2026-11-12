# Chapitre 11 — L'inférence en production : SAHI, fusion, seuils, ONNX, démo

> **D'où l'on vient.** Nous avons un détecteur entraîné sur des tuiles (chapitres 8–9), dont nous connaissons les forces et les faiblesses (chapitre 10). Il reste à en faire un **outil** : donner n'importe quelle photo de carte, sur un PC ordinaire, et obtenir la liste des défauts, réglée pour **ne rien rater**.

---

## 11.1 Le pipeline par tuiles (type SAHI)

### Pour un enfant de 10 ans
Pour lire un très grand poster avec une loupe, on le parcourt carré par carré, on note ce qu'on voit dans chaque carré, puis on regroupe les notes. Si on a noté deux fois la même chose parce que les carrés se chevauchaient, on n'en garde qu'une.

### Pour un adulte de 25 ans
**SAHI** (*Slicing Aided Hyper Inference*, 2022) est le nom de cette technique : découper, détecter, fusionner. Notre version (`src/pcbdet/infer/tiled.py`, classe `TiledPredictor`) enchaîne cinq étapes :
1. **mise à l'échelle** de l'image par le facteur qui amène les défauts à ~30 px (chapitre 8) ;
2. **découpage** en tuiles de 640 px avec 20 % de chevauchement, exactement comme à l'entraînement ; les tuiles du bord sont complétées en gris ;
3. **détection** de toutes les tuiles par lots (GPU ou CPU) ;
4. **retour** de chaque boîte aux coordonnées de l'image d'origine : on ajoute la position de la tuile, puis on divise par le facteur ;
5. **fusion** des doublons entre tuiles (section suivante).

Nous avons écrit notre propre version plutôt qu'utiliser la bibliothèque `sahi` pour trois raisons. Elle partage **le même code de tuilage** que l'entraînement (`tile_starts`), elle fonctionne avec le moteur **ONNX** sans PyTorch, et elle gère la **mise à l'échelle** et le **multi-échelle**.

---

## 11.2 Fusionner les doublons entre tuiles : l'intersection sur la plus petite boîte

### Pour un enfant de 10 ans
Un défaut à cheval sur deux carrés est vu en entier dans l'un, et seulement à moitié dans l'autre. La moitié est cachée **dans** le grand rectangle. Si un petit rectangle est presque entièrement à l'intérieur d'un grand, c'est le même défaut : on les réunit.

### Pour un adulte de 25 ans
La NMS classique compare l'IoU. Mais l'IoU entre une demi-boîte et la boîte entière vaut ~0,5, en dessous du seuil habituel de suppression. Les deux boîtes resteraient, et cela ferait **une fausse alarme**. Nous utilisons donc l'**IoS** (*Intersection over Smaller*) : l'intersection divisée par l'aire de la **plus petite** des deux boîtes. Une demi-boîte entièrement contenue dans la boîte entière a une IoS de 1. Ensuite, au lieu de supprimer, on **fusionne** (*Non-Maximum Merging*). Le groupe est remplacé par la boîte **englobante**, avec le meilleur score. Ainsi, un défaut coupé en deux moitiés vues par deux tuiles est reconstitué en une seule boîte entière (`src/pcbdet/infer/merge.py`). Depuis la correction décrite ci-dessous, seules les boîtes dont le score atteint au moins 80 % du meilleur score sont réunies ; les autres sont supprimées.

### ⚠ Le bogue que cette fusion cachait (et la leçon à en tirer)

Notre première version fusionnait **toutes** les boîtes brutes, jusqu'à une confiance de 0,001. Or un détecteur produit aussi des grandes boîtes presque sans confiance. Une petite boîte juste, à 0,8, située **à l'intérieur** d'une grande boîte à 0,002, a une IoS de 1 avec elle. Elles étaient donc « fusionnées » : le résultat prenait la taille de la grande boîte et le score de la petite. **Une bonne détection devenait une boîte géante sûre d'elle**, comptée comme fausse alarme et comme défaut manqué.

**Comment on l'a trouvé.** Pas avec les scores : en **regardant les boîtes prédites**. Elles étaient trop grandes sur DsPCBSD+, géantes sur PCB-Defect, et RT-DETR « s'effondrait » après fusion alors qu'il allait bien tuile par tuile. Pour le confirmer, on a fait tourner le détecteur **une seule fois sans fusion**, puis appliqué chaque règle hors ligne, avec le même évaluateur (`scripts/p1_13_merge_diagnostic.py`).

| Règle de fusion (validation, E004) | AP50 | Trouvés, bonne boîte | Fausses alarmes / image |
|---|---|---|---|
| NMM IoS, toutes les boîtes (ancienne) | 0,718 | 0,739 | 0,59 |
| **NMM IoS, union seulement si score ≥ 0,8 × le meilleur (retenue)** | **0,870** | **0,858** | **0,30** |
| NMS IoS (suppression, sans union) | 0,870 | 0,858 | 0,30 |
| NMS IoU | 0,893 | 0,864 | 0,35 |

**La correction** est d'une ligne (`min_ratio=0.8` dans `greedy_merge`). On ne réunit que des boîtes **aussi sûres l'une que l'autre**, comme les deux moitiés d'un défaut coupé. Les boîtes faibles qui recouvrent la bonne sont simplement supprimées. Cette règle a été choisie sur la validation. NMS IoU trouve un peu plus de défauts, mais elle double les fausses alarmes sur PKU.

**Effets :** +12 points de défauts trouvés avec une bonne boîte, et deux fois moins de fausses alarmes. Sur DsPCBSD+, on passe de 54 à 75 %. Toutes les expériences ont été réévaluées. Le classement des ablations n'a pas changé, sauf pour RT-DETR.

**Leçon :** un score bas ne dit pas **pourquoi** il est bas. Nous avions attribué les « boîtes lâches » de DsPCBSD+ à ses annotations. C'était notre code. Regardez toujours des exemples de prédictions, surtout quand un résultat vous arrange ou vous surprend.

---

## 11.3 Quel facteur d'échelle pour une image inconnue ?

### Pour un enfant de 10 ans
Avant de chercher les défauts sur une photo qu'on n'a jamais vue, on regarde la largeur des routes en cuivre. Si elles sont épaisses, la photo a été prise de près : on la rétrécit. Si elles sont fines, on l'agrandit. On veut des routes toujours aussi larges que celles que le modèle connaît.

### Pour un adulte de 25 ans
Trois situations se présentent :
1. **Station calibrée.** La caméra est fixe, la résolution connue. Le facteur est fixé une fois pour toutes. C'est le cas industriel normal, et c'est ce que nous utilisons pour les tests de chaque source d'entraînement.
2. **Nouvelle station, sans labels.** On estime l'échelle **automatiquement** à partir de la largeur dominante des pistes, que l'on ramène à 12 px (`src/pcbdet/infer/autoscale.py`). L'estimation **image par image** est bruitée : elle se trompe d'un facteur 2 sur les cartes PKU, dont le plan de masse pointillé sous le vernis ressemble à des pistes fines. La **médiane** des estimations sur un lot d'images d'une même station est en revanche fiable : c'est la stratégie « calibrée ».
3. **Aucune idée.** On lance le détecteur à **plusieurs échelles** et on fusionne. C'est plus robuste, mais plus lent, et on récolte davantage de fausses alarmes.

**Ce que ça donne sur PCB-Defect** (230 scans d'une station inconnue, E004, sans adaptation) :

| Stratégie | Facteur | Trouvés (à peu près) | Fausses alarmes / image |
|---|---|---|---|
| aucune mise à l'échelle | 1,0 | 33 % | 43 |
| estimation par image | variable | 28 % | 34 |
| **calibrée** (médiane du lot) | 0,46 | 8 % | 8,2 |
| plusieurs échelles | 0,25 à 0,7 | 20 % | 24 |
| oracle (utilise les labels) | ≈ 0,36 | 4 % | 4,3 |

Ce tableau se lit à l'envers de l'intuition. Les stratégies qui « trouvent » le plus le font en couvrant la carte de boîtes. Même à l'échelle idéale, le modèle ne reconnaît pas les défauts de cette station : **la bonne échelle est nécessaire, mais pas suffisante.** Le chapitre 10 explique pourquoi et comment on s'en sort, par l'adaptation.

**L'estimation image par image est instable sur toutes les sources.** Sur 8 images de test, elle donne 0,49 ou 1,0 pour PKU (attendu 0,5) et de 0,53 à 1,85 pour DeepPCB (attendu 1,0). **En production, calibrez un facteur par station**, avec la médiane sur des images non annotées et une vérification visuelle, puis passez-le avec `--scale`.

---

## 11.4 Un seuil par classe, choisi pour un rappel visé

### Pour un enfant de 10 ans
Certains défauts sont faciles à reconnaître : le programme est sûr de lui et on peut lui demander d'être très sûr avant de crier « défaut ! ». D'autres sont difficiles, et pour ne pas les rater, on accepte qu'il crie dès qu'il a un doute.

### Pour un adulte de 25 ans
Rater un défaut coûte plus cher qu'une fausse alarme. Au lieu du seuil unique de 0,25, on choisit pour **chaque classe** le seuil **le plus haut** qui détecte encore au moins **90 % des défauts de cette classe sur la validation**. Le critère est l'IoU ≥ 0,1, autrement dit « défaut trouvé » (`src/pcbdet/infer/thresholds.py`). Les classes faciles reçoivent un seuil haut (peu de fausses alarmes), les classes difficiles un seuil bas. Les seuils sont fixés sur la **validation**, puis appliqués tels quels au test : il n'y a aucune triche.

Seuils du modèle final (E013, `models/final/pcb_detector_thresholds.json`) :

| Classe | Seuil | Rappel en validation | Précision en validation |
|---|---|---|---|
| trou d'épingle | 0,82 | 0,90 | 0,95 |
| trou manquant | 0,78 | 0,92 | 0,97 |
| trou décentré | 0,64 | 0,90 | 0,95 |
| court-circuit | 0,58 | 0,90 | 0,96 |
| piste coupée | 0,38 | 0,90 | 0,96 |
| cuivre en trop | 0,32 | 0,90 | 0,91 |
| morsure | 0,21 | 0,90 | 0,89 |
| corps étranger sur substrat | 0,11 | 0,91 | 0,89 |
| éperon | 0,09 | 0,90 | 0,79 |
| rayure | 0,01 (plancher) | 0,84 | 0,54 |
| corps étranger sur cuivre | 0,01 (plancher) | 0,88 | 0,40 |

**Les deux dernières lignes posent un choix.** Ces classes n'atteignent jamais 90 % de rappel, donc leur seuil tombe au plancher. Elles déclenchent alors beaucoup d'alarmes faibles. Remonter leur seuil à 0,05 coûterait 3 à 4 points de rappel et ferait gagner 17 à 18 points de précision. C'est une décision métier : combien coûte un défaut manqué, combien coûte une alarme à vérifier ? Le code ne peut pas trancher à votre place.

---

## 11.5 ONNX : faire tourner le modèle sur un PC ordinaire

### Pour un enfant de 10 ans
On traduit le modèle dans une langue que tous les ordinateurs comprennent, même sans carte graphique spéciale.

### Pour un adulte de 25 ans
**ONNX** est un format standard qui décrit un réseau comme un graphe d'opérations. **ONNX Runtime** l'exécute sur CPU, sans PyTorch ni GPU. `scripts/p1_08_export_onnx.py` fait cinq choses :
1. il exporte le modèle (entrée fixe de 640 × 640, graphe simplifié) ;
2. il **vérifie** que le pipeline par tuiles donne les mêmes résultats avec ONNX qu'avec PyTorch ;
3. il **chronomètre** l'inférence sur le CPU (Ryzen 7 2700) ;
4. il calcule les seuils par classe ;
5. il range le tout dans `models/final/` : le modèle, les noms de classes et les seuils.

| Mesure | Valeur |
|---|---|
| Parité ONNX / PyTorch, AP50 sur la validation | 0,8956 / 0,8956 |
| Temps par tuile 640 px, CPU Ryzen 7 2700 | ≈ 0,1 s |
| Recadrage DsPCBSD+ ou image DeepPCB (1 tuile) | 0,10 s |
| Photo PKU complète (≈ 3 000 px, 6 tuiles à ×0,5) | 0,65 s |
| Taille du fichier | ≈ 38 Mo |

Un détail qui a compté : notre backend ONNX faisait au départ une NMS en float64 sur des tenseurs float32. Cela donnait un écart de parité de quelques millièmes, corrigé depuis. **Vérifier la parité** n'est pas une formalité : c'est ce test qui l'a révélé.

---

## 11.6 La démonstration

```bash
./.venv/Scripts/python.exe -I scripts/demo.py ma_carte.jpg --scale 0.4      # facteur connu (station calibrée) : recommandé
./.venv/Scripts/python.exe -I scripts/demo.py ma_carte.jpg                  # estimation automatique (peu fiable image par image)
./.venv/Scripts/python.exe -I scripts/demo.py ma_carte.jpg --scale multi    # aucune idée de l'échelle
```
Le script écrit `ma_carte_pred.jpg` (les défauts encadrés et nommés) et `ma_carte_pred.json` (boîtes en pixels de l'image d'origine, classe, score, facteur utilisé, nombre de tuiles, temps).

**Exemple 1 : une carte PKU de test** (carte 06, jamais vue), avec `--scale 0.5`. Elle compte 5 trous manquants annotés.

![Démo sur une carte PKU](figures/fig22_demo_pku.jpg)

Les 5 défauts sont trouvés, avec une confiance d'environ 0,8 et une boîte correcte (IoU de 0,78 à 0,90). Il y a aussi 3 fausses alarmes :
- un 6e « trou manquant » à 0,80 : c'est l'erreur systématique de la carte 06, une pastille dont le trou est en partie bouché par la soudure (chapitre 10) ;
- une « piste coupée » à 0,71 ;
- un « éperon » à 0,26.

Avec `--scale auto`, l'estimation donne ×1,0 au lieu de ×0,5, et le résultat se dégrade (13 détections). D'où la consigne de 11.3.

**Exemple 2 : un scan PCB-Defect, sans adaptation.** 36 alarmes, presque toutes « corps étranger » ou « rayure », à côté des vrais défauts. C'est le problème (3) en une image.

![Démo sur PCB-Defect sans adaptation](figures/fig23_demo_pcbdefect_sans_adaptation.jpg)

---

## Lien avec la suite
La Partie 1 est terminée : nous avons un détecteur de PCB nus qui fonctionne quelle que soit la taille de l'image, réglé pour le rappel et utilisable sur CPU. On sait aussi ce qu'il faut faire pour une nouvelle station : l'adapter avec quelques images annotées (chapitre 10). Le rapport intermédiaire `reports/rapport_partie1.md` en fait le bilan chiffré. La Partie 2 s'attaque aux **cartes assemblées**. Les défauts y sont plus variés, les exemples annotés plus rares, et il faut comparer trois façons de faire. Chapitre 12.
