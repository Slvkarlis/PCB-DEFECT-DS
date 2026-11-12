# Chapitre 5 — Mesurer : IoU, précision, rappel, AP, et pourquoi il faut tout ventiler

> **D'où l'on vient.** Notre détecteur produit des boîtes avec une classe et un score (chapitre 4). Pour savoir s'il est bon, et surtout pour **tester vos hypothèses** sur les causes de vos 5 problèmes, il faut des mesures précises et honnêtes. Ce chapitre explique chaque mesure du projet, avec les chiffres réels de la reproduction de votre première tentative (expérience E000).

---

## 5.1 L'IoU : « cette boîte tombe-t-elle sur le défaut ? »

### Pour un enfant de 10 ans
Tu poses deux feuilles transparentes rectangulaires l'une sur l'autre : celle du professeur (la bonne réponse) et la tienne. Plus elles se recouvrent, mieux c'est. Si elles se recouvrent presque entièrement, ta réponse est juste.

### Pour un adulte de 25 ans
**IoU** (*Intersection over Union*) = aire commune ÷ aire totale couverte par les deux boîtes. Elle vaut entre 0 (boîtes disjointes) et 1 (boîtes identiques). Une prédiction compte comme correcte si son IoU avec une boîte de vérité terrain de la même classe dépasse un seuil :
- **0,5** : le standard (`mAP50`) ;
- **0,5 à 0,95** : la moyenne sur 10 seuils de plus en plus exigeants (`mAP50-95`), qui récompense les boîtes très bien ajustées ;
- **0,1** : notre critère **« défaut trouvé »**. Pour un opérateur, une boîte mal cadrée qui pointe le bon endroit reste utile. C'est d'autant plus vrai que, pour de très petits défauts et des annotations lâches (PKU), l'IoU 0,5 est très sévère.

![IoU sur un vrai défaut](figures/fig05_iou.png)

*Figure 5.1 — Trois prédictions possibles pour le même défaut DeepPCB : bonne (IoU ≈ 0,8), mal cadrée (≈ 0,4, comptée fausse à 0,5 mais « trouvée » à 0,1), à côté (0).*

---

## 5.2 Vrais positifs, faux positifs, faux négatifs ; précision et rappel

### Pour un enfant de 10 ans
Tu cherches les œufs de Pâques dans le jardin.
- Les **œufs trouvés** sont des réussites.
- Les **cailloux ramassés en croyant que c'étaient des œufs** sont des fausses alarmes.
- Les **œufs oubliés** sont des ratés.

Le **rappel**, c'est « quelle part des œufs as-tu trouvée ? ». La **précision**, c'est « dans ton panier, quelle part sont de vrais œufs ? ».

### Pour un adulte de 25 ans
À un seuil de confiance donné :
- **VP** (vrai positif) : une prédiction appariée à un défaut réel. L'appariement est glouton, des scores les plus hauts aux plus bas, et chaque défaut ne peut être pris qu'une fois.
- **FP** (faux positif) : une prédiction sans défaut correspondant. Ce sont vos « bruits », problème (5).
- **FN** (faux négatif) : un défaut réel sans prédiction. Ce sont vos « défauts manqués », problème (4).
- **Rappel** = VP / (VP + FN) ; **précision** = VP / (VP + FP).

Pour l'inspection, on suit aussi deux mesures **au niveau de la carte** :
- **rappel image** : la part des cartes défectueuses signalées. Une carte est signalée si au moins une détection dépasse le seuil.
- **fausse alarme sur carte saine** : la part des cartes **sans défaut** signalées à tort. Nous utilisons pour cela les photos de référence de PKU et les modèles de DeepPCB.

Et le nombre moyen de **fausses alarmes par image**.

### Exemple chiffré : votre première tentative reproduite (E000)
YOLO11n, entraîné comme vous sur des photos PKU entières réduites à 640 px, puis testé sur **deux cartes jamais vues** (06 et 11), au seuil par défaut de 0,25 :

| Mesure | Valeur | Lecture |
|---|---|---|
| Rappel (IoU 0,5) | 0,875 | 1 défaut sur 8 est manqué : votre problème (4) |
| Précision | 0,43 | plus d'une détection sur deux est fausse : votre problème (5) |
| Fausses alarmes par image | 5,8 | un opérateur devrait vérifier ~6 fausses alarmes par carte |
| Cartes saines signalées | 2 sur 2 | aucune carte saine ne passe |

Ces chiffres sont mesurés sur les images complètes, par **notre** code d'évaluation et non par Ultralytics, avec des cartes absentes de l'entraînement. Ils sont nettement moins bons que les « ~99 % mAP50 » publiés sur PKU, qui découpent ce jeu par image et non par carte (chapitre 6).

---

## 5.3 La courbe précision-rappel et l'AP (*Average Precision*)

### Pour un enfant de 10 ans
Si tu ramasses tout ce qui ressemble un peu à un œuf, tu trouves tous les œufs, mais aussi plein de cailloux. Si tu ne ramasses que ce qui est sûrement un œuf, ton panier est propre, mais tu en oublies. L'AP, c'est une note unique qui dit « à quel point tu es bon sur tous ces réglages à la fois ».

### Pour un adulte de 25 ans
En faisant varier le seuil de confiance de 1 à 0, on trace la **courbe précision-rappel**. L'**AP** est l'aire sous cette courbe, calculée comme dans le benchmark COCO : moyenne de la précision sur 101 niveaux de rappel, après avoir rendu la courbe décroissante. L'AP ne dépend **d'aucun seuil**, ce qui permet de comparer des modèles sans débat sur le réglage. Le **mAP** est la moyenne des AP sur les classes.

Notre implémentation (`src/pcbdet/eval/detection.py`) a été vérifiée contre la bibliothèque de référence `pycocotools` : écart maximal de 10⁻¹⁷ sur 5 jeux aléatoires × 4 tranches de taille × 3 classes (`tests/test_detection_metrics.py`).

### Quand / Pourquoi / Comment
- **Quand ?** Pour comparer des modèles (ablations) : on compare les AP sur la **validation**.
- **Pourquoi pas seulement l'AP ?** Parce qu'en production, on travaille à **un** seuil. On rapporte donc aussi le rappel, la précision et les fausses alarmes à un **point de fonctionnement**.
- **Comment ?** `scripts/p1_05_evaluate.py --exp E001 --split val` produit tous ces chiffres.

---

## 5.4 Pourquoi un score global ne suffit jamais : les ventilations

### Pour un enfant de 10 ans
Si ta moyenne de classe est 15/20, cela ne dit pas si tu as 20 en dessin et 2 en maths. Pour savoir où travailler, il faut le détail par matière.

### Pour un adulte de 25 ans
Un score global cache tout. Nous rapportons **toujours** :
- **par classe** : les morsures de souris sont plus dures que les courts-circuits ;
- **par taille apparente du défaut**, en pixels dans l'entrée du réseau : moins de 16, de 16 à 32, de 32 à 64, 64 et plus. C'est ce qui teste l'hypothèse « les défauts manqués sont les petits » ;
- **par source** : DsPCBSD+, PKU, DeepPCB, PCB-Defect. Un modèle peut être excellent sur une source et mauvais sur une autre ;
- **sans tenir compte de la classe** (« y a-t-il un défaut ici ? ») : c'est ce qui compte pour l'opérateur, et c'est la seule façon d'évaluer une classe jamais vue (`missing_pad`).

Les classes qu'une source n'annote pas ne sont pas évaluées sur cette source. Si PKU n'annote pas les rayures, une rayure détectée sur une carte PKU n'est pas forcément une erreur.

### Les benchmarks saturés ne prouvent rien
Sur PKU, les articles publient ~99 % mAP50. Notre audit montre pourquoi c'est trompeur. Les images d'une même carte sont **la même photo**, avec un défaut collé numériquement à un endroit différent. Un découpage aléatoire met donc en test des photos que le modèle a déjà vues en entraînement, à un défaut près. Seuls comptent les résultats sur des **cartes jamais vues**, et, mieux encore, sur une **autre source** (chapitre 10).

---

## Lien avec la suite
Nous savons mesurer. La première chose à mesurer, ce n'est pas un modèle : ce sont **les données**. Combien de cartes différentes ? Quelle taille font les défauts ? Les labels sont-ils cohérents ? Y a-t-il des fuites ? C'est l'**audit**, chapitre 6, qui a remis en cause plusieurs de nos hypothèses de départ.
