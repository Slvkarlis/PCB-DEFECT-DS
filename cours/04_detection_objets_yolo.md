# Chapitre 4 — La détection d'objets et YOLO

> **D'où l'on vient.** Un CNN transforme une image en grilles de caractéristiques de plus en plus grossières (chapitre 3). Il faut maintenant lui faire produire une réponse exploitable par un opérateur d'inspection : **où** sont les défauts, **de quel type**, et **avec quelle certitude**.

---

## 4.1 Classer, détecter, segmenter

### Pour un enfant de 10 ans
- **Classer**, c'est dire « sur cette photo, il y a un chat ».
- **Détecter**, c'est entourer chaque chat d'un rectangle et écrire « chat » à côté.
- **Segmenter**, c'est colorier exactement les pixels de chaque chat.

### Pour un adulte de 25 ans
| Tâche | Sortie | Dans ce projet |
|---|---|---|
| Classification | une étiquette par image | classement de vignettes de joints de soudure (Partie 2) |
| Détection | une liste de boîtes (x1, y1, x2, y2) + classe + confiance | défauts de PCB nus (Partie 1) |
| Segmentation d'instances | un masque de pixels par objet | anomalies de cartes assemblées VisA (Partie 2) |

Pour l'inspection, la **détection** est le bon compromis. Elle dit à l'opérateur où regarder et quel défaut c'est, sans exiger d'annoter chaque pixel, ce qui serait très coûteux.

---

## 4.2 La boîte, la classe et la confiance

### Pour un enfant de 10 ans
Pour chaque défaut trouvé, le programme dessine un rectangle, écrit le nom du défaut et une note entre 0 et 1 qui dit « à quel point il est sûr de lui ». 0,9, c'est « presque sûr » ; 0,1, c'est « peut-être… ».

### Pour un adulte de 25 ans
Chaque **détection** comprend :
- une **boîte** : coordonnées des coins en pixels. Les fichiers YOLO stockent plutôt le centre, la largeur et la hauteur, divisés par la taille de l'image (`classe cx cy w h`, entre 0 et 1). Voir `src/pcbdet/common/boxes.py` pour les conversions.
- une **classe** : l'une de nos 11 classes unifiées (`configs/taxonomy.yaml`).
- un **score de confiance** entre 0 et 1.

On ne garde que les détections dont la confiance dépasse un **seuil**. C'est un réglage capital :
- un seuil **bas** : on rate peu de défauts (bon **rappel**), mais on a beaucoup de fausses alarmes ;
- un seuil **haut** : peu de fausses alarmes, mais on rate davantage de défauts.

Ultralytics utilise 0,25 par défaut, une valeur arbitraire. Puisque vous voulez **privilégier le rappel**, nous choisirons un seuil **par classe** à partir d'un rappel visé (chapitre 11).

### Quand / Pourquoi / Comment
- **Quand ?** À chaque prédiction. L'évaluation se fait avec un seuil quasi nul (0,001), puis on étudie l'effet du seuil.
- **Pourquoi ?** Le score permet de **trier** les détections et de choisir son compromis entre défauts manqués et fausses alarmes.
- **Comment ?** `model.predict(..., conf=0.001)`, puis filtrage (`src/pcbdet/infer/thresholds.py`).

---

## 4.3 Le principe de YOLO (*You Only Look Once*)

### Pour un enfant de 10 ans
On pose une grille sur l'image, comme un quadrillage de bataille navale. Chaque case regarde ce qu'il y a autour d'elle et répond en une seule fois : « il y a un défaut dont le centre est chez moi, voici son rectangle et son nom ». Tout se fait en un seul coup d'œil, d'où le nom « on ne regarde qu'une fois ».

### Pour un adulte de 25 ans
YOLO est un détecteur **à une étape**. Le réseau se compose de trois parties :
1. un **dorsal** (*backbone*) : le CNN du chapitre 3, qui produit les cartes P3, P4 et P5 ;
2. un **cou** (*neck*) : il remonte et mélange les informations entre niveaux. On sur-échantillonne P5 pour l'ajouter à P4, puis à P3, afin que les grilles fines profitent du contexte des grilles grossières ;
3. une **tête** (*head*) **par niveau**. Chaque case de chaque grille prédit des scores de classe et la distance aux quatre bords d'une boîte.

YOLO11 est **sans ancres** (*anchor-free*) : chaque case prédit directement les distances aux bords. Ces distances sont décrites par une petite distribution de probabilité (*Distribution Focal Loss*, d'où le terme `dfl_loss`). Pendant l'entraînement, un **assignateur** décide quelles cases sont responsables de quel objet. Sur nos tuiles, un défaut de 10 px n'a qu'une poignée de cases P3 pour lui (figure ci-dessous), d'où l'intérêt d'une grille P2 plus fine.

![Grilles P2 à P5 sur un vrai défaut](figures/fig06_strides.png)

*Figure 4.1 — Une morsure de souris de DsPCBSD+, mise à l'échelle comme à l'entraînement (16 × 14 px), avec les grilles des quatre niveaux. En P3, la grille la plus fine du YOLO standard, le défaut touche environ 4 cases ; en P2, environ 16.*

### Quand / Pourquoi / Comment
- **Quand ?** Pour une détection rapide, y compris sur CPU, ce qui est l'un de vos objectifs.
- **Pourquoi YOLO ?** C'est la famille la plus utilisée en industrie, bien outillée (Ultralytics) et exportable en ONNX. Elle offre aussi un bon compromis entre vitesse et précision.
- **Comment ?** `YOLO("yolo11s.pt").train(...)`, encapsulé dans `src/pcbdet/train/yolo_train.py`, qui lit nos fichiers `configs/experiments/*.yaml`.

---

## 4.4 La suppression des doublons (NMS)

### Pour un enfant de 10 ans
Plusieurs cases voisines voient le même défaut et dessinent chacune leur rectangle. On garde celui qui a la meilleure note et on efface les autres qui se superposent trop.

### Pour un adulte de 25 ans
La **suppression des non-maxima** (*Non-Maximum Suppression*, NMS) trie les boîtes par confiance, garde la meilleure, supprime celles qui la recouvrent au-delà d'un seuil d'**IoU** (chapitre 5), puis recommence. YOLO11 en a besoin après le réseau. **YOLO26**, plus récent, est « de bout en bout » : il apprend à ne produire qu'une seule boîte par objet, sans NMS, ce qui simplifie l'export.

Dans notre pipeline par tuiles, il existe un second type de doublon : un défaut à cheval sur deux tuiles est vu deux fois. Une fois entier, une fois coupé. Le NMS classique les garde parfois tous les deux, parce que l'IoU entre une demi-boîte et la boîte entière est faible. Nous utilisons donc une **fusion** basée sur l'**intersection rapportée à la plus petite** boîte (chapitre 11).

---

## 4.5 Les autres familles : RT-DETR (transformers)

### Pour un enfant de 10 ans
Au lieu d'une grille où chaque case répond pour elle-même, on a une petite équipe de 300 « enquêteurs ». Chacun peut regarder toute l'image et se partager le travail : « je m'occupe de ce défaut-là, toi de celui-ci ».

### Pour un adulte de 25 ans
**RT-DETR** (*Real-Time DEtection TRansformer*) combine un dorsal CNN avec un **transformer**. Un mécanisme d'**attention** permet à chaque position de tenir compte de toutes les autres. Un ensemble fixe de **requêtes** apprises produit directement les objets, sans NMS. Il est souvent plus précis sur le contexte global, mais plus lourd. Dans le dépôt de référence que vous aviez cité, c'est le meilleur modèle, avec un mAP50-95 de 0,66 sur leur jeu fusionné. Nous le comparons à YOLO à budget d'entraînement égal (chapitre 9).

---

## 4.6 Les augmentations de données

### Pour un enfant de 10 ans
Pour apprendre à reconnaître un défaut, c'est mieux de le voir sous tous les angles, à la lumière et dans l'ombre. On fabrique donc des variantes de chaque photo : retournée, plus sombre, un peu floue. Le modèle apprend que ce sont toujours les mêmes défauts.

### Pour un adulte de 25 ans
Les **augmentations** transforment aléatoirement chaque image d'entraînement à chaque époque. Le jeu de données paraît ainsi plus grand et plus varié. Il existe deux familles :
- les **géométriques** : retournements, changement d'échelle (±50 %), translation, et la **mosaïque**, qui colle 4 images en une ;
- les **photométriques** : teinte, saturation et luminosité (HSV), flou, bruit, compression JPEG, contraste.

Une augmentation n'est utile que si elle imite une variation **réelle**. Une carte n'a pas de « haut » : le retournement vertical est légitime (`flipud: 0.5` dans toutes nos expériences). La couleur du vernis (vert, bleu, rouge, noir) et l'éclairage varient d'une usine à l'autre : c'est l'objet de l'ablation photométrique (chapitre 9).

---

## Lien avec la suite
Nous avons un détecteur qui produit des boîtes avec un score. Mais « ça a l'air de marcher » ne suffit pas : il faut **mesurer**. Combien de défauts sont trouvés ? Combien de fausses alarmes ? Sur quelles classes, quelles tailles, quelles sources ? Les métriques du chapitre 5 sont ce qui nous a permis de tester vos hypothèses au lieu de les supposer vraies.
