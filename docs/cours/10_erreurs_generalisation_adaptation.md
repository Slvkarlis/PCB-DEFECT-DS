# Chapitre 10 — Regarder les erreurs, tester la généralisation, adapter à une nouvelle station

> **D'où l'on vient.** Les ablations (chapitre 9) ont désigné un modèle final, E013, sur des cartes inédites de **sources déjà vues**. Ce chapitre pose trois questions plus dures :
> - quelles erreurs fait-il, et pourquoi ?
> - marche-t-il sur une source qu'il n'a **jamais** vue (votre problème 3) ?
> - sinon, que faut-il faire pour qu'il y marche ?

---

## 10.1 Regarder les erreurs une à une

### Pour un enfant de 10 ans
Quand tu rates un exercice, savoir que tu as « 7 sur 10 » ne t'aide pas beaucoup. Ce qui t'aide, c'est de regarder **chaque** faute : une erreur de calcul, une consigne mal lue, une question pas comprise ? On ne corrige pas de la même façon.

### Pour un adulte de 25 ans
`scripts/p1_07_error_analysis.py` classe chaque erreur du modèle final sur le test, au seuil 0,25. Pour un **défaut manqué**, la première règle qui s'applique donne la cause :
- **mauvaise classe** : une boîte au bon endroit, mais avec un autre type ;
- **boîte imprécise** : une boîte qui recouvre le défaut, mais mal (IoU entre 0,1 et 0,5) ;
- **score trop bas** : la bonne boîte existe, mais sous le seuil ;
- **minuscule** : le défaut fait moins de 12 px dans le réseau ;
- **rien** : aucune boîte du tout.

| Source | Défauts manqués | Score trop bas | Boîte imprécise | Mauvaise classe | Minuscule | Rien du tout |
|---|---|---|---|---|---|---|
| DeepPCB | 55 | 24 | 11 | 5 | 0 | 15 |
| DsPCBSD+ | 971 | 293 | 335 | 90 | 54 | 199 |
| PKU | 23 | 6 | 14 | 2 | 0 | 1 |

*Comptage par classe : un défaut trouvé mais mal classé compte comme manqué. Les chiffres « bonne boîte » du chapitre 9 ne regardent pas la classe.*

**Lecture :**
- Presque toutes les erreurs viennent de DsPCBSD+.
- **Un tiers sont des boîtes imprécises.** Le modèle a vu le défaut, mais il le délimite autrement que l'annotateur. Pour une rayure ou un corps étranger, où commence et où finit le défaut ? Deux humains ne mettraient pas la même boîte.
- **Un tiers ont un score trop bas.** Ce sont des défauts « vus mais pas assez sûrs ». Les seuils par classe (chapitre 11) en récupèrent une partie.
- **Un cinquième ne sont pas vus du tout.** Ce sont surtout des éperons et des morsures minuscules, peu contrastés.

Côté **fausses alarmes**, on regarde les plus sûres d'elles, une par une (`results/experiments/E013_yolo26s_negall/errors/test_tiled_mr0.8_fp_bg_*.jpg`). Trois cas se présentent :
- **DeepPCB : la même erreur, recopiée.** La plupart des fausses alarmes les plus sûres sont **au même endroit d'un même dessin** : un bout de piste interrompu volontairement, pris pour une « piste coupée ». DeepPCB contient plusieurs images d'un même dessin, donc une seule confusion devient une vingtaine de fausses alarmes.
- **DsPCBSD+ : des cas ambigus.** Les fausses alarmes les plus sûres sont des « trous décentrés » sur des trous légèrement excentrés. Certains ressemblent à de vrais défauts non annotés, d'autres sont dans la tolérance. Où s'arrête un perçage « un peu décentré » ? L'annotateur a tranché d'une façon, le modèle d'une autre. Ce ne sont pas des erreurs grossières, mais une frontière floue dans les labels.
- **PKU : la même photo, encore.**

Sur PKU, les 140 alarmes « sur du fond » des 123 photos de test reviennent aux mêmes endroits. Toutes les photos d'une carte PKU sont la même photo (chapitre 6), donc une erreur systématique, comme une pastille au trou bouché par la soudure prise pour un trou manquant, se répète sur chaque photo. Un opérateur, lui, la verrait une fois.

### ⚠ L'erreur qui était la nôtre
Avant la correction de la fusion des tuiles (chapitre 11), cette même analyse, faite sur E004 en validation, classait **525 défauts manqués de DsPCBSD+ en « boîtes imprécises »**. Nous les avions attribuées à des annotations lâches. C'était notre bogue. Si nous nous étions contentés des tableaux de scores, nous l'aurions encore. C'est en **affichant les boîtes** que le problème est apparu : des boîtes géantes, sûres d'elles, autour de petits défauts bien détectés.

**Règle de travail :** quand un chiffre surprend, ou quand une explication arrange tout le monde (« ce sont les annotations »), allez regarder les images.

---

## 10.2 Une source jamais vue : le test « leave-one-source-out »

### Pour un enfant de 10 ans
Tu as appris à reconnaître les chiens sur des photos de ton quartier. On te montre maintenant des photos prises dans un autre pays, avec un autre appareil, sous un autre ciel. Reconnais-tu encore les chiens ?

### Pour un adulte de 25 ans
On entraîne un modèle **sans** une des trois sources, puis on le teste **sur** cette source (E020 à E022). C'est la simulation la plus simple de votre problème (3) : une nouvelle station d'inspection.

| Source retirée, puis testée | Défauts trouvés quand la source est vue | Défauts trouvés quand elle est retirée | Fausses alarmes / image |
|---|---|---|---|
| DeepPCB | 98 % | **25 %** | 4,2 |
| PKU | 99 % | **10 %** | **117** |
| DsPCBSD+ | 84 % | **9 %** | 0,05 |

*Défauts trouvés « à peu près au bon endroit » (IoU ≥ 0,1), fusion corrigée.*

**Le modèle s'effondre**, de deux façons opposées. Sur DsPCBSD+, il ne voit presque rien. Sur PKU, il voit des défauts partout. Dans les deux cas, il ne reconnaît pas, sur une nouvelle source, des défauts qu'il trouve très bien ailleurs. Nous l'avons vérifié visuellement (`results/partie1/figures/loso_examples.jpg`) : ce n'est pas un bogue.

⚠ **Contradiction avec l'hypothèse de départ.** On espérait que « plus de sources variées » mène à la généralisation. Avec deux sources au lieu de trois, ce n'est clairement pas le cas.

---

## 10.3 Le test final pré-enregistré : PCB-Defect

Avant toute évaluation (JOURNAL D010), nous avons fixé les règles :
- PCB-Defect ne sert ni à entraîner, ni à choisir, ni à régler ;
- la stratégie d'échelle déclarée est la stratégie « calibrée » (chapitre 11) ;
- les seuils viennent de la validation.

C'est une vraie nouvelle station : cartes artisanales simple face, sans vernis, cuivre brossé sur fond jaune, scanner à plat.

**Résultat (E004) :** 2 % des défauts trouvés avec une bonne boîte, et 9,3 fausses alarmes par image. Aucune stratégie d'échelle ne sauve la situation, pas même l'échelle « idéale » qui triche en utilisant les labels (chapitre 11).

Les boîtes prédites font en médiane **5 fois** la taille des vrais défauts (447 px contre 85 px). Le modèle « voit qu'il y a quelque chose », mais il ne sait pas quoi, ni où exactement.

**Et avec des augmentations de couleur ?** E006 et E012 ont été entraînés avec des teintes, éclairages, flous et bruits très variés. Ils deviennent plus **prudents** (1 à 2 fausses alarmes par image au lieu de 9), mais ils ne trouvent **pas** plus de défauts (6 % au mieux). Le changement entre deux stations est plus profond qu'une question de couleurs : texture du cuivre, procédé de gravure, forme des défauts, éclairage, optique.

### Pourquoi ? L'écart de domaine
Un détecteur supervisé apprend **tout** ce qui distingue un défaut du reste dans ses images d'entraînement : la forme, mais aussi la texture du cuivre, le contraste, le bruit du capteur, la netteté. Sur une nouvelle station, une partie de ces indices change. Le modèle n'a aucun moyen de savoir lesquels étaient « essentiels » et lesquels étaient « accidentels ». On appelle cela l'**écart de domaine** (*domain shift*). C'est la règle en vision industrielle, pas l'exception.

---

## 10.4 La solution : adapter le modèle avec quelques images de la nouvelle station

### Pour un enfant de 10 ans
Tu connais déjà bien les chiens. Dans le nouveau pays, il suffit qu'on te montre quelques chiens d'ici en te disant « ça aussi, c'est un chien », et tu les reconnais vite. Tu n'as pas besoin de tout réapprendre.

### Pour un adulte de 25 ans
**Le protocole a été fixé avant les résultats** (JOURNAL D015), pour qu'on ne puisse pas l'ajuster après coup.

1. **Découpage par dessin de circuit.** PCB-Defect contient 22 dessins, chacun en plusieurs copies. Les copies d'un même dessin restent toujours du même côté :
   - 5 dessins pour l'adaptation (53 images) ;
   - 1 dessin pour choisir la meilleure époque (16 images) ;
   - **16 dessins pour le test (161 images)**, seuls chiffres rapportés.
2. **Courbe d'apprentissage.** On adapte avec 5, 10, 25 puis 53 images. Les sous-ensembles sont emboîtés (les 5 font partie des 10, etc.), pour isoler l'effet du nombre d'images. Les essais à 10 et 53 images sont répétés avec 3 graines.
3. **Entraînement court** à partir du modèle général (E004) : taux d'apprentissage 5 fois plus petit, 60 à 200 époques selon la taille.
4. **Rejeu** (*replay*) : chaque lot contient autant de tuiles des sources d'origine que de tuiles nouvelles. Sans cela, le modèle « oublie » ce qu'il savait.
5. **Classe inconnue.** « Pastille manquante » n'existe dans aucune source d'entraînement. Ses zones sont peintes en gris (ignorées) : on n'apprend au modèle ni que c'est un défaut, ni que c'est du fond.
6. **Critère de succès annoncé :** au moins 50 % des défauts trouvés avec une bonne boîte et au plus 2 fausses alarmes par image, avec une perte d'au plus 3 points sur les sources d'origine.

![Courbe d'adaptation](figures/fig25_adaptation_courbe.png)

| Images annotées | Trouvés, bonne boîte | À peu près | Alarmes justes | Fausses alarmes / image | Perte sur les sources d'origine |
|---|---|---|---|---|---|
| 0 | 2 % | 7 % | 2 % | 9,3 | — |
| 5 | 60 % | 70 % | 51 % | 3,6 | −5,5 points |
| 10 (3 graines) | 70–72 % | 80–81 % | 73–77 % | 1,4–1,7 | −3,5 à −4,4 |
| 25 | 79 % | 87 % | 80 % | 1,3 | −1,4 |
| 53 (3 graines) | 84–85 % | 89–91 % | 82–85 % | 1,0–1,2 | −2,0 à −3,6 |

*5 types connus, 1 025 défauts, 16 dessins jamais vus.*

**Ce que disent ces chiffres :**
- **Dès 5 images**, le modèle passe de 2 % à 60 %. L'essentiel de ce qu'il sait sur les défauts se transfère : il lui manquait surtout de savoir à quoi ressemble *cette* station.
- **Avec 53 images**, il retrouve sur la nouvelle station son niveau habituel (≈ 85 %). Les 3 graines sont à ±1 point.
- **Le critère de performance est atteint dès 10 images.**
- **Le critère « pas d'oubli » n'est atteint qu'en partie.** La perte, surtout sur DsPCBSD+, va jusqu'à 5,5 points.

**Ventilations (53 images, E031) :**
- par type : court-circuit 92 %, piste coupée 91 %, cuivre en trop 93 %, éperon 85 %, morsure 68 %. La morsure est la plus difficile, comme partout ;
- par dessin : de 57 à 82 %, médiane 71 % (« pastille manquante » comprise). Aucun dessin n'échoue ;
- « pastille manquante » : 1 à 5 % seulement. C'est normal : le modèle a appris que ce n'est pas l'un de ses types. **Une nouvelle classe exige ses propres annotations.**

![Avant / après adaptation](figures/fig24_adaptation_avant_apres.jpg)

*Mêmes scans de test, à gauche sans adaptation, à droite après adaptation avec 53 images. Vert : vérité terrain. Rouge : alarmes du modèle. Sans adaptation, les boîtes couvrent des pans entiers de la carte. Après, elles se posent sur les défauts. Les boîtes vertes restées seules sont souvent des « pastilles manquantes », type non appris.*

**Et un modèle de base plus « robuste » ?** Partir de E012 (augmentations de couleur fortes) au lieu de E004 donne 65 % au lieu de 70–72 % à 10 images, et 83 % au lieu de 84–85 % à 53 images. Aucun avantage : cette piste est close.

### Quand / Pourquoi / Comment
- **Quand ?** À chaque nouvelle station : nouvelle caméra, nouvel éclairage, nouveau procédé de fabrication ou nouveau type de carte.
- **Pourquoi ça marche ?** Le modèle général a déjà appris ce qu'est une piste coupée ou un court-circuit. L'adaptation lui apprend seulement **à quoi ressemble cette station**. Cela demande 100 fois moins d'images que l'apprentissage initial.
- **Comment ?**
  1. Calibrer le facteur d'échelle de la station (chapitre 11).
  2. Annoter 10 images, et y inclure des cartes saines.
  3. Lancer `scripts/p1_12_adapt_pcbdefect_data.py` (préparation), puis `scripts/train.py configs/experiments/E030_adapt_E004_adapt10_s42.yaml` (≈ 8 min sur la RTX 4060 Ti ; 14 min pour 53 images).
  4. Vérifier sur quelques images. Si c'est insuffisant, annoter jusqu'à 25 à 50 images.
  5. Garder un modèle par station. Le modèle général reste celui des stations d'origine.

---

## Lien avec la suite
Nous savons maintenant ce que vaut le détecteur, où il se trompe, et comment le mettre en service sur une nouvelle station. Il reste à en faire un outil utilisable : une inférence par tuiles robuste, des seuils réglés pour le rappel, et un modèle qui tourne sur CPU. Chapitre 11.
