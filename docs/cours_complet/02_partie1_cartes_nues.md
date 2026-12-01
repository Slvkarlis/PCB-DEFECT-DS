# Partie B — Partie 1 du projet : les défauts des cartes nues

## Chapitre 6 — La première tentative et ses 5 problèmes

### Ce qui avait été fait

Au départ, un petit modèle **YOLO11n** avait été entraîné sur un seul jeu de photos, **PKU-Market-PCB** (6 types de
défauts), avec les réglages par défaut. Avec ces réglages, chaque photo (environ 3 000 pixels de large) est **réduite à
640 pixels** avant d'être donnée au modèle.

Le résultat était décevant, avec **5 problèmes** constatés :

| # | Problème constaté | Hypothèse de départ (à vérifier) |
|---|---|---|
| 1 | La taille de l'image donnée change fortement les détections. | La réduction à 640 px écrase les défauts (« effondrement de résolution »). |
| 2 | Le jeu de données est de mauvaise qualité. | Défauts synthétiques, peu de cartes différentes. |
| 3 | Le modèle ne marche que sur ce type de carte. | Pas assez de cartes différentes à l'entraînement. |
| 4 | Beaucoup de défauts manqués. | Même cause que le problème 1. |
| 5 | Beaucoup de fausses alarmes. | Pas assez d'exemples de zones **sans** défaut, labels incohérents. |

:::retenir
Le fil rouge de tout le projet : **une hypothèse n'est pas une vérité**. Chaque idée a été testée par une expérience
avant d'être retenue. Certaines hypothèses ont été confirmées ; d'autres ont été **contredites** par les mesures.
:::

### Les expériences sont numérotées

Chaque essai porte un numéro, pour pouvoir le retrouver :
- **E000** : la première tentative, refaite à l'identique pour avoir un point de comparaison ;
- **E001 à E039** : les expériences de la partie 1 ;
- **E100 à E120** : la partie 2 ;
- **C01, C02, C03** : le détecteur de composants de la plateforme.

Les décisions sont notées **D001, D002…** dans `JOURNAL.md` (et **D-P01, D-P02…** pour la plateforme).

## Chapitre 7 — Les données : regarder avant d'entraîner

:::image
Avant de cuisiner, un bon cuisinier vérifie ses ingrédients. Si la farine est pleine de cailloux, la meilleure recette
du monde ne sauvera pas le gâteau. En IA, c'est pareil : on **audite** les données avant d'entraîner quoi que ce soit.
:::

### Les quatre jeux de cartes nues

| Jeu | Contenu | Rôle | Ce que l'audit a découvert |
|---|---|---|---|
| **DsPCBSD+** | 10 259 petites images de 226 px, 20 276 défauts | entraînement principal | défauts **minuscules** (20 px en médiane) ; aucune image de carte saine ; pas d'identifiant de carte |
| **PKU-Market-PCB** | 693 photos de 10 cartes, environ 2 950 défauts | entraînement | toutes les photos d'une même carte sont **la même photo**, avec des défauts **collés numériquement** |
| **DeepPCB** | 1 500 paires d'images en noir et blanc, environ 10 000 défauts | entraînement | le découpage officiel mélange des images d'une même carte entre entraînement et test |
| **PCB-Defect** | 230 scans de 22 dessins de cartes, 1 704 défauts | **test final uniquement** | un type de défaut inconnu des autres jeux (« pastille manquante ») ; cartes faites à la main |

![PKU : plusieurs « photos » d'une même carte sont en réalité la même photo, avec des défauts ajoutés à différents endroits.](cours/figures/fig11_pku_same_photo.png)

La découverte sur PKU est importante : comme toutes les photos d'une carte sont la même photo, une erreur du modèle se
**répète** sur environ 60 images. Cela gonfle artificiellement les fausses alarmes de PKU, et cela explique en partie
le problème 2 (« données de mauvaise qualité »).

### Une seule liste de défauts pour tous les jeux

Chaque jeu appelait les défauts à sa façon. Le projet a créé une **taxonomie unifiée** de **11 classes** (une liste
commune de types de défauts), vérifiée en regardant des planches d'exemples à l'œil (décision D004) :

| Présentes dans tous les jeux | Propres à un seul jeu |
|---|---|
| piste coupée, court-circuit, morsure, éperon, cuivre en trop | trou d'épingle, trou manquant, trou décentré, rayure, corps étranger sur cuivre, corps étranger sur substrat |

Un défaut propre à un jeu n'est évalué **que** sur ce jeu : on ne reproche pas au modèle de ne pas trouver une rayure
sur une image où personne n'a annoté les rayures.

### Un découpage sans fuite

Pour que le test soit honnête, les trois tas (entraînement, validation, test) ont été coupés **par carte** :
- PKU : les cartes 06 et 11 sont réservées au test ;
- DeepPCB : par groupe d'images ;
- DsPCBSD+ (sans identifiant de carte) : en regroupant les images qui se ressemblent (« hash perceptuel »).

Contrôle final : **0** image presque identique à cheval sur deux tas (`reports/audit/leakage.json`).

:::retenir
- On audite les données avant d'entraîner : PKU cachait une seule photo par carte.
- 11 classes communes, chacune évaluée seulement là où elle est annotée.
- Découpage par carte : aucune carte du test n'est vue à l'entraînement.
- PCB-Defect n'a servi **qu'au test final** : c'est le juge le plus sévère.
:::

## Chapitre 8 — Le problème de l'échelle et la solution des tuiles

C'est le chapitre clé de la partie 1. Il répond aux problèmes 1 et 4.

:::image
Imaginez que vous appreniez à reconnaître des fourmis en les regardant à la loupe. Si on vous montre ensuite une photo
prise de très loin, les fourmis ne sont plus que des points : vous ne les reconnaissez plus. Ce n'est pas que vous êtes
mauvais : c'est que vous avez appris à une **certaine taille**. Un réseau de neurones a exactement le même défaut.
:::

### L'hypothèse de départ : l'effondrement de résolution

Quand on réduit une photo de 3 000 px à 640 px, tout est divisé par environ 5. Un défaut de 25 pixels n'en fait plus
que 5 : il devient difficile à voir. C'était l'**hypothèse de départ** pour expliquer les problèmes 1 et 4. Une
hypothèse n'est qu'une idée : il fallait la vérifier par une mesure. Spoiler : la mesure a montré qu'elle n'était **pas
la cause principale**.

![Hypothèse de départ (pas la cause principale, voir plus bas) : réduire une grande photo à 640 px rend les défauts minuscules.](cours/figures/fig03_resolution_collapse.png)

### L'expérience : les mêmes défauts, dans des images de tailles différentes

On prend les photos PKU de test (environ 3 000 px de large). Autour d'un défaut, on découpe un carré (un
**recadrage**) de 640, 1 024, 1 536 ou 2 048 px, ou bien on garde la photo entière. Chaque image est donnée à deux
petits modèles identiques (YOLO11n) qui ne travaillent pas de la même façon :

- **Modèle A, la première tentative.** Il a appris sur des photos entières réduites à 640 px. Et quelle que soit
  l'image qu'on lui donne, il la **réduit à 640 px** avant de regarder. Donc plus l'image donnée est grande, plus le
  défaut est rétréci.
- **Modèle B, les tuiles à échelle fixe.** Il réduit toujours l'image de moitié (×0,5), puis la découpe en tuiles de
  640 px. Le défaut garde donc **toujours la même taille**, quelle que soit l'image donnée.

Un défaut PKU typique mesure environ **65 pixels** sur la photo d'origine. Voici la taille qu'il a **quand le modèle le
regarde**, et la part des défauts trouvés :

| Image donnée | Modèle A : taille du défaut vue | Modèle A : défauts trouvés | Modèle B : taille vue | Modèle B : défauts trouvés |
|---|---|---|---|---|
| recadrage 640 px | ≈ 65 px (pas réduit) | **0,7 %** | ≈ 33 px | 91 % |
| recadrage 1 024 px | ≈ 41 px | 34 % | ≈ 33 px | 92 % |
| recadrage 1 536 px | ≈ 27 px | 73 % | ≈ 33 px | 90 % |
| recadrage 2 048 px | ≈ 21 px | 87 % | ≈ 33 px | 90 % |
| photo entière (≈ 3 000 px) | ≈ 14 px (**comme à l'entraînement**) | 88 % | ≈ 33 px | 92 % |

### Ce que le tableau montre

Si l'hypothèse de départ était juste (« défaut trop petit = défaut raté »), le modèle A devrait faire **mieux** quand le
défaut est **plus gros**. C'est l'inverse : il fait 0,7 % quand le défaut est le plus gros (65 px) et 88 % quand il est
le plus petit (14 px).

L'explication : le modèle A a appris sur des défauts d'environ 14 px. Il les cherche **à cette taille-là**. Plus le défaut
vu s'éloigne de 14 px, moins il le reconnaît, même s'il est plus gros et plus net. C'est l'histoire des fourmis à
l'envers : on a appris à les reconnaître de loin, et de près on ne les reconnaît plus.

Une deuxième mesure le confirme dans l'autre sens. On donne au modèle A la photo entière, mais réduite à 2 560 px au lieu
de 640 px : les défauts sont 4 fois plus gros que d'habitude, et son score s'effondre (mAP50 0,765 → 0,032).

Le modèle B, lui, voit toujours les défauts à environ 33 px, la taille où il a appris. Il reste donc autour de 90 % sur
toutes les lignes.

### Conclusion : hypothèse corrigée

- **La vraie cause du problème 1 est le décalage d'échelle.** Un détecteur ne marche bien qu'à la **taille apparente**
  où il a appris. Si on lui montre les défauts plus gros **ou** plus petits, il les rate.
- **L'« effondrement de résolution » existe, mais il coûte peu ici.** Sur la photo entière, les défauts PKU réduits font
  encore environ 14 px : le modèle A en trouve 88 %, contre 92 % pour le modèle B. Il deviendrait grave pour des défauts
  beaucoup plus petits.
- **Le tuilage règle les deux à la fois.** Il fixe la taille apparente des défauts, et il évite de trop les réduire.

### La solution en deux gestes

**1. Normaliser l'échelle.** On redimensionne chaque image pour que les pistes fassent environ 12 pixels de large et
les défauts environ 30 pixels. Concrètement : ×1,42 pour DsPCBSD+, ×0,5 pour PKU, ×1 pour DeepPCB. Ainsi, le modèle
voit toujours les défauts **à la même taille apparente**.

**2. Découper en tuiles.** Au lieu de réduire la grande photo, on la découpe en **carrés de 640 px** (les tuiles), qui
se chevauchent de 20 % pour qu'aucun défaut ne soit coupé en deux sans être vu en entier dans au moins une tuile.
Le modèle analyse chaque tuile, puis on rassemble les résultats.

![Le tuilage : la grande photo est découpée en carrés de 640 px qui se chevauchent.](cours/figures/fig04_tiling_grid.png)

>> Grande photo | Mise à l'échelle (pistes ≈ 12 px) | Découpage en tuiles de 640 px | Détection sur chaque tuile | Fusion des boîtes

:::attention
Le tuilage règle le problème de la **taille de l'image**, mais pas celui du **facteur d'échelle**. Si on donne au modèle
une échelle fausse (×1 au lieu de ×0,5 pour PKU), son rappel tombe de 92 % à 42 %. Pour une nouvelle caméra, le facteur
doit donc être **calibré une fois** (mesuré sur quelques images, puis vérifié à l'œil). L'estimation automatique image
par image s'est révélée trop instable (elle donne tantôt ×0,49, tantôt ×1,0 sur des photos PKU dont le bon facteur est ×0,5).
:::

### Questions fréquentes sur ce chapitre

**Le modèle B a-t-il été entraîné comme le modèle A ?** Presque. Même réseau (YOLO11n), mêmes poids de départ, mêmes
cartes PKU d'entraînement (01, 04, 05, 07, 08, 12), mêmes retournements au hasard, mêmes réglages, même graine (42),
et aucun des deux n'a vu de carte saine. Seules deux choses changent : la **préparation des images** (photo entière
réduite à 640 px pour A ; photo ×0,5 découpée en tuiles pour B) et la durée (150 passages sur les données pour A, 80 pour
B, qui voit plus d'images par passage). Ainsi, la différence de résultat vient de la préparation des images.

**Alors réduire la photo, c'est mauvais ?** Non. Le problème n'est pas de réduire : c'est que la réduction est **fixe**.
Le logiciel ramène toujours l'image entière à 640 px, quelle que soit sa taille. La taille du défaut **après réduction**
dépend donc de la photo de départ. Calcul pour un défaut de 65 px (ce n'est pas une mesure) :

| Largeur de la photo de départ | Taille du défaut une fois la photo réduite à 640 px |
|---|---|
| 1 500 px | ≈ 28 px |
| 3 000 px (les photos d'entraînement) | ≈ 14 px : la taille apprise |
| 6 000 px | ≈ 7 px |

Le modèle A ne marche bien que sur la ligne du milieu, et seulement parce que ses photos d'entraînement avaient cette
taille-là. Une autre caméra, une autre distance ou une autre carte changent la taille du défaut, et le modèle ne s'adapte pas.

**C'est quoi exactement une tuile ?** Un carré de 640 px découpé dans la photo **déjà mise à l'échelle**, comme un
carreau dans un carrelage. Pour une photo PKU de 3 000 px :

1. On réduit **une seule fois** toute la photo d'un facteur fixe (×0,5) : elle fait 1 500 px. Ce facteur est choisi pour
   que les défauts fassent ≈ 30 px.
2. On la découpe en carrés de 640 px qui se chevauchent de 20 %.
3. Le modèle analyse chaque carré **tel quel** : il fait déjà 640 px, il n'est plus réduit.
4. On replace chaque boîte trouvée à sa position dans la photo entière, puis on fusionne les boîtes en double
   (un défaut vu dans deux carrés qui se chevauchent).

Donc, à l'intérieur d'une tuile, rien n'est réduit **de nouveau** ; mais la photo n'est pas à sa résolution d'origine :
elle a été mise à l'échelle avant le découpage. Le facteur est choisi **par caméra**, pas par photo : la taille du défaut
ne dépend plus de la taille de la photo.

**Le modèle B est-il magique ?** Non, il obéit à la même règle. Si on change son facteur : ×0,5 (sa valeur
d'apprentissage) → 92 % des défauts trouvés ; ×0,25 (défauts deux fois plus petits) → 75 % ; ×1 (deux fois plus gros)
→ 42 %. Il reste vers 90 % dans le tableau plus haut uniquement parce que le tuilage lui montre toujours les défauts à la
taille apprise.

:::retenir
- Un détecteur ne marche qu'à la **taille apparente** où il a appris.
- La solution : mettre à l'échelle, puis découper en tuiles de 640 px qui se chevauchent.
- Résultat : le rappel ne dépend plus de la taille de la photo (problèmes 1 et 4 réglés en grande partie).
:::

## Chapitre 9 — Entraîner et comparer : une seule chose à la fois

:::image
Pour savoir si c'est l'engrais qui fait pousser vos tomates, vous ne changez pas en même temps l'engrais, l'arrosage et
l'exposition au soleil. Vous changez **une seule chose** et vous comparez. En IA, une expérience où l'on ne change
qu'une chose s'appelle une **ablation**.
:::

### Les ablations

Toutes les variantes ont été comparées **sur la validation** (jamais sur le test), en ne changeant qu'un réglage à la fois.
Pour savoir ce qui est du vrai progrès et ce qui est du hasard, le même modèle a été entraîné 3 fois avec des points de
départ différents (les **graines** 42, 43, 44) : l'écart dû au hasard vaut environ ±0,7 point de rappel.

| Expérience | Ce qui change | Défauts trouvés (bonne boîte) | Fausses alarmes / image | Cartes saines en alarme |
|---|---|---|---|---|
| E001 (3 graines) | YOLO11s, point de départ | 85–86 % | 0,30–0,34 | 11–20 % |
| E002 / E003 | modèle plus petit / plus gros | 84 % / 87 % | 0,36 / 0,41 | 18 % / 20 % |
| E004 | YOLO26s (version plus récente) | 86 % | 0,30 | 16 % |
| E006 | fortes variations de couleur | 84 % | 0,37 | 17 % |
| E007 | **aucune** carte saine à l'entraînement | 86 % | 0,51 | **61 %** |
| E008 | **toutes** les cartes saines | 87 % | 0,33 | **7 %** |
| E009 | RT-DETR (autre type de détecteur) | **90 %** | 0,84 | 13 % |
| **E013** | **YOLO26s + toutes les cartes saines** | 87 % | **0,27** | **3 %** |

### Ce qu'on en apprend

- **Montrer des cartes saines pendant l'entraînement est le levier principal contre les fausses alarmes.** Sans elles,
  61 % des cartes saines déclenchent une alarme ; avec toutes, seulement 3 à 7 %. Le problème 5 est réglé.
  *Image simple : pour apprendre ce qu'est un défaut, il faut aussi voir beaucoup de cartes sans défaut.*
- La taille du modèle et les variations de couleur restent **dans le bruit** du hasard : elles n'aident pas vraiment.
- **RT-DETR** trouve plus de défauts (surtout les minuscules : 72 % contre 47 %), mais fait près de **3 fois plus de
  fausses alarmes** et coûte 5 fois plus cher à entraîner. Il reste une piste pour un « mode haut rappel ».

**Modèle final retenu : E013** (YOLO26s + toutes les cartes saines, décision D017).

:::retenir
- Une ablation = changer une seule chose et comparer sur la validation.
- Les cartes saines à l'entraînement font passer les cartes saines en alarme de 61 % à 3 %.
- Le modèle final des cartes nues est **E013**. Il n'a plus jamais été modifié ensuite.
:::

## Chapitre 10 — Le bogue de la fusion des tuiles : regarder les boîtes

Ce chapitre raconte une erreur, parce qu'elle apprend beaucoup.

### Ce qui se passait

Avec les tuiles qui se chevauchent, un défaut placé à la frontière est vu **deux fois**. Il faut alors **fusionner** les
deux boîtes. L'ancienne règle de fusion réunissait parfois une **petite boîte juste** avec une **grande boîte presque
sans confiance**, et gardait le bon score. Résultat : des boîtes beaucoup trop grandes, comptées comme fausses
(mauvaise IoU), donc des défauts « manqués » qui avaient en fait été trouvés.

### Comment il a été découvert

Les scores de DsPCBSD+ étaient bas, et on pensait que ses annotations étaient « lâches ». C'est en **regardant les
boîtes prédites** une par une que le bogue est apparu.

### La correction et son effet

Nouvelle règle (D016) : on garde la boîte la plus sûre, et on ne réunit deux boîtes que si la seconde a au moins
**80 % du score** de la première. Sur la validation :

| | Avant | Après |
|---|---|---|
| Défauts trouvés avec une bonne boîte | 74 % | **86 %** |
| Fausses alarmes par image | 0,59 | **0,30** |
| DsPCBSD+ seul | 54 % | **75 %** |

Toutes les expériences ont été réévaluées avec la nouvelle fusion.

:::attention
**Un score bas ne dit jamais pourquoi il est bas.** L'explication « les annotations sont mauvaises » semblait logique,
mais elle était fausse. Il faut toujours regarder des exemples concrets avant de conclure.
:::

## Chapitre 11 — Une nouvelle station : le vrai problème de la généralisation

C'est le problème 3 : « le modèle ne marche que sur ce type de carte ».

:::image
Un élève qui a toujours fait ses exercices avec le même professeur, dans la même salle, avec la même écriture au
tableau, peut être perdu le jour où un autre professeur écrit autrement. Il connaît la matière, mais pas **dans ces
conditions-là**. On appelle ça un **écart de domaine**.
:::

### Sans adaptation, le modèle échoue

Deux tests le montrent :
- **retirer un jeu entier de l'entraînement, puis le tester** : DeepPCB 25 %, PKU 10 %, DsPCBSD+ 9 % de défauts trouvés,
  alors que les mêmes jeux donnent 84 à 99 % quand ils sont vus à l'entraînement ;
- **PCB-Defect**, le jeu jamais vu, avec un protocole écrit **avant** de regarder les résultats (D010) : la stratégie
  déclarée à l'avance (échelle calibrée) ne trouve que **8 %** des défauts, même à peu près au bon endroit. Les stratégies
  qui semblent en trouver plus (jusqu'à 33 %) le font en **couvrant la carte de boîtes** (jusqu'à 43 fausses alarmes par
  image). Même à l'échelle idéale, le modèle ne reconnaît pas ces défauts : ses boîtes sont environ 5 fois trop grandes.

Ajouter des variations de couleur à l'entraînement ne change rien. **L'hypothèse « plus de diversité suffit » est
contredite.** Changer de caméra, d'éclairage ou de procédé de fabrication suffit à faire échouer un détecteur supervisé.

### La solution : adapter avec quelques images de la nouvelle station

On réentraîne brièvement le modèle sur **quelques images annotées** de la nouvelle station, mélangées à des tuiles
d'origine pour qu'il n'oublie pas ce qu'il savait. Protocole fixé avant les résultats (D015) : PCB-Defect est coupé par
dessin de carte (5 dessins pour adapter, 16 pour tester).

| Images annotées de la nouvelle station | Défauts trouvés (bonne boîte) | Fausses alarmes / image |
|---|---|---|
| 0 | 2 % | 9,3 |
| 5 | 60 % | 3,6 |
| 10 | 70–72 % | 1,4–1,7 |
| 25 | 79 % | 1,3 |
| 53 | **84–85 %** | 1,0–1,2 |

![Avant et après adaptation sur une carte PCB-Defect.](cours/figures/fig24_adaptation_avant_apres.jpg)

**En pratique** : on garde un modèle adapté par station. On annote 10 images pour démarrer, puis 25 à 50 pour revenir
au niveau normal. Un type de défaut jamais appris (« pastille manquante ») n'est pas détecté : il faudrait l'annoter.

:::retenir
- Sur une station inconnue, le détecteur trouve seulement 2 % des défauts : c'est un **écart de domaine**.
- 10 images annotées de la nouvelle station suffisent pour 71 % ; 53 images pour 84 %.
- Le problème 3 n'a pas de solution magique : il faut **adapter** le modèle à chaque station.
:::

## Chapitre 12 — Mise en production et bilan de la partie 1

### Les seuils par classe

Toutes les classes ne sont pas aussi faciles. Pour chaque classe, on choisit le **seuil le plus haut qui garde 90 % de
rappel** sur la validation. On privilégie donc le rappel : rater un défaut coûte plus cher qu'une fausse alarme.

Deux classes difficiles (rayure, corps étranger sur cuivre) n'atteignent jamais 90 % : leur seuil descend au minimum
(0,01), et leurs alarmes ne sont justes qu'à 54 % et 40 %. C'est un réglage connu et documenté.

### ONNX : le même modèle, sans les outils d'entraînement

Le modèle est exporté au format **ONNX**. Contrôle : même score qu'avant export (0,8956 contre 0,8956). Il tourne sur un
processeur ordinaire : 0,1 s par tuile sur le PC d'origine, environ **0,4 s par tuile** sur le PC actuel, sans GPU.

### Les résultats finaux du modèle E013

Test sur des cartes **jamais vues** des trois jeux d'entraînement, 6 476 défauts :

| Jeu | Défauts trouvés (bonne boîte) | À peu près au bon endroit | Alarmes justes | Fausses alarmes / image |
|---|---|---|---|---|
| DeepPCB | 97,3 % | 97,9 % | 90,5 % | 0,31 |
| DsPCBSD+ | 78,0 % | 84,3 % | 86,9 % | 0,23 |
| PKU | 96,6 % | 98,9 % | 79,1 % | 1,27 |
| **Ensemble** | **85,2 %** | **89,5 %** | **87,1 %** | **0,29** |

Par taille de défaut, la faiblesse est claire : les défauts **minuscules** (moins de 16 px) ne sont trouvés qu'à **50 %**,
contre 87 à 93 % pour les petits et moyens. Ils viennent presque tous de DsPCBSD+.

Face à la première tentative, sur les mêmes photos PKU de test : **96,6 %** de défauts trouvés au lieu de 87,5 %, et
**1,27** fausse alarme par photo au lieu de 5,8.

![Démonstration du modèle final sur une photo PKU.](cours/figures/fig22_demo_pku.jpg)

### Le bilan des 5 problèmes

| Problème | Ce qui a été fait | Résultat | Statut |
|---|---|---|---|
| 1. La taille de l'image change tout | échelle normalisée + tuiles | même rappel quelle que soit la taille | réglé |
| 2. Données de mauvaise qualité | audit, 11 classes, nettoyage, découpage par carte | 0 quasi-doublon entre entraînement et test | traité |
| 3. Pas de généralisation | adaptation avec quelques images | 0 image : 2 % ; 10 images : 71 % ; 53 : 84 % | réglé **avec** adaptation |
| 4. Défauts manqués | tuiles, seuils orientés rappel, fusion corrigée | 85 % avec une bonne boîte | réglé sauf les défauts minuscules (50 %) |
| 5. Fausses alarmes | cartes saines à l'entraînement | 0,29 par image ; 6 % de cartes saines en alarme | réglé |

:::retenir
- Modèle final **E013** : 85 % des défauts trouvés avec une bonne boîte, 0,29 fausse alarme par image, sur des cartes jamais vues.
- Il tourne sur un PC ordinaire (ONNX, CPU).
- Reste difficile : les défauts minuscules, et toute nouvelle station demande une adaptation.
:::

:::question
1. Pourquoi la première tentative trouvait-elle 0,7 % des défauts sur une image de 640 px et 88 % sur la photo entière ?
2. Quel réglage a fait passer les cartes saines en alarme de 61 % à 3 % ?
3. Qu'est-ce qu'un « écart de domaine » ? Comment le projet le corrige-t-il ?
4. Quelle leçon tirer du bogue de la fusion des tuiles ?
:::
