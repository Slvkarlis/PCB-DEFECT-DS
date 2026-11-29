# Partie A — Les bases pour tout comprendre

## Chapitre 1 — Le circuit imprimé et ses défauts

:::image
Un circuit imprimé, c'est comme le plan d'une ville vu d'avion. Les **pistes de cuivre** sont les routes, et elles
relient les **pièces électroniques**, qui sont les maisons. Si une route est coupée, le courant ne passe plus. Si deux
routes se touchent alors qu'elles ne devraient pas, c'est un **court-circuit** : l'appareil peut ne pas marcher, ou même brûler.
:::

### Carte nue et carte assemblée

Une carte électronique se fabrique en deux grandes étapes, et on l'inspecte après chacune :

| Étape | Ce qu'on voit | Défauts recherchés | Partie du projet |
|---|---|---|---|
| **Carte nue** (PCB, *Printed Circuit Board*) | une plaque avec des pistes de cuivre et des trous, sans aucune pièce | piste coupée, court-circuit, morsure (un « grignotage » du bord d'une piste), éperon (une petite pointe de cuivre qui dépasse), cuivre en trop, trou manquant ou décentré, rayure, saleté | Partie 1 |
| **Carte assemblée** (PCBA, *PCB Assembly*) | la même plaque avec les composants soudés dessus | composant manquant, déplacé, tourné, en trop ; soudure ratée ; patte tordue ; composant fondu ou brûlé | Partie 2 |

### Pourquoi automatiser l'inspection

Les défauts font souvent **quelques dixièmes de millimètre** sur une carte de plusieurs centimètres. Un humain qui
regarde des centaines de cartes par jour se fatigue et finit par en rater. Les usines utilisent donc des machines
d'**inspection optique automatique** (AOI) : une caméra, un bon éclairage, et un programme qui décide.

Il existe deux grandes familles de programmes :
- **comparer** la carte à une carte parfaite (ou au plan de fabrication) et signaler les différences ;
- **apprendre** à reconnaître les défauts à partir d'exemples : c'est l'**apprentissage automatique** (*machine learning*).

Le projet utilise et compare les deux.

:::retenir
- Carte **nue** = cuivre seul ; carte **assemblée** = avec les composants.
- Les défauts sont minuscules : c'est pour ça qu'on automatise.
- Deux façons de faire : comparer à une référence, ou apprendre à partir d'exemples.
:::

## Chapitre 2 — Ce qu'est une image pour un ordinateur

:::image
Pour un ordinateur, une photo n'est pas « une carte électronique ». C'est un grand **tableau de nombres**, comme une
mosaïque faite de petits carreaux de couleur. Chaque carreau s'appelle un **pixel**. L'ordinateur ne voit que les
nombres ; c'est à nous de lui apprendre ce que ces nombres veulent dire.
:::

![Une image n'est qu'un tableau de pixels, chacun avec une valeur de couleur.](cours/figures/fig01_image_pixels.png)

### Pixels et taille d'une image

Une image de 3 000 × 2 000 pixels contient 6 millions de pixels. Chaque pixel a trois nombres (rouge, vert, bleu),
de 0 à 255. Une photo de carte prise au téléphone ou par une caméra d'usine fait souvent plusieurs milliers de pixels de côté.

### La « taille apparente » : l'idée la plus importante du projet

Un défaut réel mesure, par exemple, 0,3 mm. Mais sur la photo, il occupe un certain **nombre de pixels**, et ce nombre
dépend de la photo :
- photo prise de près ou en haute résolution : le défaut fait peut-être 40 pixels ;
- même carte, photo réduite à 640 pixels de large : le même défaut ne fait plus que 4 ou 5 pixels.

Le défaut n'a pas changé. Sa **taille apparente** (sa taille en pixels) a changé. Vous verrez au chapitre 8 que c'est
**la cause principale** des problèmes de la première tentative : un modèle ne reconnaît bien les défauts qu'à la taille
apparente où il les a appris, ni beaucoup plus petits, ni beaucoup plus gros.

:::retenir
- Une image = un tableau de nombres (pixels).
- Un même défaut peut faire 40 pixels ou 4 pixels selon la photo : c'est sa **taille apparente**.
- Un modèle qui a appris sur des défauts de 30 pixels ne reconnaît pas bien des défauts de 4 pixels.
:::

## Chapitre 3 — Comment une machine apprend à voir

:::image
Imaginez que vous apprenez à un enfant à reconnaître un chat. Vous ne lui donnez pas une définition ; vous lui montrez
des centaines de photos en disant « chat » ou « pas chat ». À force, il remarque tout seul les oreilles pointues, les
moustaches, la forme des yeux. Un **réseau de neurones** apprend exactement comme ça : avec beaucoup d'exemples et des corrections.
:::

### Le réseau de neurones, en très simple

Un réseau de neurones est un programme qui contient des **millions de petits réglages** (on les appelle les **poids**).
Au départ, ces réglages sont au hasard, donc le réseau répond n'importe quoi.

**L'entraînement** se passe en boucle :
1. on montre une image au réseau ;
2. il donne sa réponse (par exemple « un court-circuit ici ») ;
3. on compare avec la bonne réponse, écrite à l'avance par un humain : c'est l'**annotation** (ou le **label**) ;
4. on modifie très légèrement les réglages pour que la réponse soit un peu meilleure la prochaine fois ;
5. on recommence avec l'image suivante, des milliers de fois.

Un passage complet sur toutes les images d'entraînement s'appelle une **époque**. Un entraînement dure souvent
50 à 100 époques.

### Les convolutions : des petites loupes

Pour les images, on utilise des **réseaux convolutifs**. Une **convolution**, c'est une petite loupe (par exemple de
3 × 3 pixels) qui glisse sur toute l'image et qui réagit à un motif précis : un bord, un coin, une ligne fine.
Les premières couches du réseau détectent des motifs simples (bords) ; les couches suivantes combinent ces motifs pour
reconnaître des choses plus compliquées (« une piste avec une encoche », « un composant rectangulaire »).

![Une convolution : une petite fenêtre glisse sur l'image et calcule une réponse à chaque position.](cours/figures/fig02_convolution.png)

### Entraînement, validation, test : les trois tas d'images

C'est la règle la plus importante de tout le projet. On coupe les images en **trois tas séparés** :

| Tas | À quoi il sert | Image simple |
|---|---|---|
| **Entraînement** (*train*) | le réseau apprend dessus | les exercices du cahier |
| **Validation** (*val*) | on compare les réglages et on choisit le meilleur modèle | les devoirs à la maison, pour s'entraîner |
| **Test** | on mesure le résultat final, **une seule fois**, à la fin | l'examen, avec des sujets jamais vus |

Si une image de l'examen a été vue pendant l'entraînement, la note est faussée : le réseau a pu « apprendre par cœur »
au lieu de comprendre. On appelle ça une **fuite** de données. Le projet a fait très attention à ce point : par exemple,
toutes les photos d'une même carte vont dans le même tas.

:::attention
**Le piège de l'apprentissage par cœur.** Un modèle peut avoir 99 % de bonnes réponses sur ses images d'entraînement
et 10 % sur des images nouvelles. Seul le score sur des images **jamais vues** compte. C'est pour ça que, dans tout ce
cours, les chiffres annoncés sont mesurés sur le tas « test ».
:::

### Apprentissage supervisé et non supervisé

- **Supervisé** : on donne au réseau des exemples **annotés** (« ici il y a un court-circuit »). Il apprend à reconnaître
  ce qu'on lui a montré. C'est le cas du détecteur de défauts (partie 1) et du détecteur de composants.
- **Non supervisé** (détection d'anomalies) : on ne montre **que des cartes normales**. Le programme apprend à quoi
  ressemble « normal » et signale tout ce qui s'en écarte. C'est le cas de PatchCore (partie 2 et plateforme).

:::retenir
- Un réseau de neurones apprend en ajustant des millions de réglages, à partir d'exemples annotés.
- Trois tas d'images : entraînement, validation, test. Le test ne sert qu'une fois, à la fin.
- Supervisé = on montre des défauts ; non supervisé = on montre seulement du normal.
:::

## Chapitre 4 — Trouver des objets dans une image : la détection et YOLO

:::image
Un détecteur d'objets, c'est quelqu'un qui regarde une photo et qui **entoure** au feutre chaque chose intéressante,
en écrivant à côté ce que c'est et à quel point il en est sûr : « court-circuit, sûr à 87 % ».
:::

### Ce que sort un détecteur

Pour chaque objet trouvé, le détecteur donne :
- une **boîte** (un rectangle : position et taille) ;
- une **classe** (le type : court-circuit, piste coupée, résistance, condensateur…) ;
- un **score de confiance** entre 0 et 1.

On garde seulement les boîtes dont le score dépasse un **seuil**. Seuil bas : on trouve plus de défauts, mais on a plus
de fausses alarmes. Seuil haut : moins de fausses alarmes, mais on rate plus de défauts. Choisir le seuil, c'est choisir
un compromis.

### YOLO

**YOLO** (*You Only Look Once*, « on ne regarde qu'une fois ») est une famille de détecteurs très utilisée parce
qu'elle est rapide. Le projet a utilisé plusieurs versions :
- **YOLO11n** (le plus petit) dans la première tentative ;
- **YOLO11s** et **YOLO26s** (taille « small ») pour le détecteur de défauts ; c'est **YOLO26s** qui a été retenu (modèle **E013**) ;
- **YOLO11s** pour le détecteur de composants de la plateforme ;
- **RT-DETR**, un autre type de détecteur, essayé pour comparaison.

### Les boîtes en double

Un détecteur propose souvent plusieurs boîtes pour le même objet. Une étape de nettoyage, la **NMS**
(*non-maximum suppression*, « suppression des non-maximums »), garde la meilleure boîte et supprime celles qui se
chevauchent trop. Retenez ce point : le **mélange des boîtes** a causé un vrai bogue dans le projet (chapitre 10).

:::retenir
- Un détecteur donne des boîtes, avec une classe et un score.
- Le seuil règle le compromis : trouver plus de défauts ou faire moins de fausses alarmes.
- YOLO est rapide ; le modèle final des cartes nues est un YOLO26s (E013).
:::

## Chapitre 5 — Mesurer : savoir si c'est bien ou pas

Sans mesure, on ne peut rien affirmer. Ce chapitre explique tous les chiffres que vous verrez ensuite.

:::image
Pensez à un **détecteur de fumée**. On lui demande deux choses : sonner quand il y a vraiment le feu (ne rien rater),
et ne pas sonner quand on fait juste griller du pain (pas de fausses alarmes). Ces deux qualités sont exactement le
**rappel** et les **fausses alarmes**.
:::

### Le rappel : combien de vrais défauts on trouve

**Rappel = défauts trouvés ÷ défauts réellement présents.**

Exemple pour comprendre : sur 100 vrais défauts, le modèle en trouve 85. Le rappel est de 85 %. Il en a raté 15 :
ce sont les **faux négatifs** (des défauts manqués).

Pour une inspection, c'est souvent la mesure la plus importante : un défaut raté part chez le client.

### La précision et les fausses alarmes

**Précision = alarmes justes ÷ toutes les alarmes.** Si le modèle sonne 100 fois et que 87 alarmes correspondent à un
vrai défaut, la précision est de 87 %. Les 13 autres sont des **faux positifs** (des fausses alarmes).

Le projet donne aussi souvent :
- le nombre de **fausses alarmes par image** (par exemple 0,29 : une fausse alarme toutes les 3 à 4 images) ;
- le pourcentage de **cartes saines en alarme** (des cartes sans aucun défaut que le modèle signale quand même).

### L'IoU : la boîte est-elle au bon endroit ?

Trouver « un défaut quelque part » ne suffit pas : il faut que la boîte soit au bon endroit. On mesure le
**recouvrement** entre la boîte du modèle et la boîte de l'annotation : c'est l'**IoU** (*Intersection over Union*).
0 = les boîtes ne se touchent pas ; 1 = elles sont identiques.

Dans le projet :
- « trouvé, **bonne boîte** » veut dire IoU ≥ 0,5 ;
- « trouvé **à peu près au bon endroit** » veut dire IoU ≥ 0,1.

![L'IoU : la surface commune des deux boîtes divisée par la surface totale qu'elles couvrent.](cours/figures/fig05_iou.png)

### L'AUROC : savoir trier les cartes

Pour les cartes assemblées, le programme donne un **score d'anomalie** par carte (plus il est haut, plus la carte
paraît anormale). L'**AUROC** (ou I-AUROC, « I » pour image) répond à une question simple :

> Si je prends au hasard une carte anormale et une carte normale, quelle est la chance que la carte anormale ait le score le plus haut ?

- **1,0** = le tri est parfait ;
- **0,5** = c'est du hasard, comme pile ou face ;
- en pratique, **0,96** est très bon, **0,70** est médiocre.

L'AUROC ne dépend pas du seuil : il mesure si le score **sépare** bien les deux sortes de cartes. Le seuil vient après.

### Le mAP

Pour les détecteurs, on voit aussi le **mAP50** (« mean Average Precision » à IoU 0,5) : une note entre 0 et 1 qui
résume à la fois le rappel et la précision, pour tous les seuils et toutes les classes. Plus c'est haut, mieux c'est.
Il sert surtout à **comparer** deux modèles entre eux.

:::retenir
- **Rappel** : combien de vrais défauts on trouve. **Précision** : combien d'alarmes sont justes.
- **IoU** : la boîte est-elle au bon endroit ? (0,5 = bonne boîte).
- **AUROC** : le score sépare-t-il les cartes normales des anormales ? (1 = parfait, 0,5 = hasard).
- Un chiffre seul ne suffit jamais : on regarde par source, par taille de défaut, par classe.
:::

:::question
1. Un modèle trouve 45 défauts sur 50 et fait 5 fausses alarmes. Quel est son rappel ? Sa précision ?
2. Pourquoi ne faut-il jamais mesurer un modèle sur ses images d'entraînement ?
3. Un score d'anomalie a un AUROC de 0,5. Que pensez-vous de ce score ?
4. Pourquoi un défaut de 0,3 mm peut-il « disparaître » quand on réduit une photo ?
:::
