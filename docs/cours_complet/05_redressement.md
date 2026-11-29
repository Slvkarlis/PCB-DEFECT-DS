# Partie E — L'histoire du redressement (27 → 28 novembre)

Cette partie raconte les derniers jours du projet. Elle est importante parce qu'elle montre **toute la démarche** en
petit : un problème trouvé, une solution, une vérification honnête qui révèle un nouveau problème, un essai de
correction qui échoue, et une décision prise en connaissance de cause.

## Chapitre 25 — Le problème : une photo tournée de 12°

### Comment on l'a découvert

En préparant les échantillons de test (`samples/`), on a pris la photo de pcb3 aux broches tordues et on l'a
**tournée de 12°**, un peu réduite (×0,8) et assombrie, pour imiter une carte posée un peu de travers sous la caméra.

![Échantillon 7 : la même carte pcb3, tournée de 12°, réduite et assombrie.](samples/07_identification_pcb3_tournee.jpg)

Résultat :
- l'**identification** (ORB + RANSAC) la reconnaissait sans problème ;
- mais le **module d'anomalies** répondait « **produit inconnu** » : pas de verdict du tout.

En mesurant plus loin, c'était pire encore : une rotation de **5°** suffisait à faire passer une carte **normale** pour
anormale (pcb2 : score 0,86 → 1,12, pour un seuil de 0,95).

### Pourquoi

Rappelez-vous le chapitre 14 : PatchCore compare chaque petit morceau de la photo à sa banque de morceaux **normaux**,
appris sur des photos toutes cadrées de la même façon. Si la carte est tournée, chaque morceau est vu **de travers** :
il ne ressemble plus aux morceaux de la banque, donc tout paraît anormal… ou tellement différent que le produit n'est
plus reconnu.

:::image
C'est comme reconnaître un visage sur une photo posée **à l'envers** : toutes les pièces sont là, mais vous avez
beaucoup plus de mal, parce que vous avez appris les visages à l'endroit.
:::

Sur une vraie ligne de production, une carte n'est jamais posée exactement pareil. Il fallait corriger.

## Chapitre 26 — La solution : redresser la photo sur la carte identifiée

### L'idée

L'identification (chapitre 19) calcule déjà **comment** la photo est tournée, zoomée et décalée par rapport à la photo
de référence de la carte. On utilise ce calcul pour **remettre la photo droite**, dans le cadre exact de la référence,
**avant** de la donner à PatchCore. Ensuite, on remet la carte de chaleur dans le cadre de la photo d'origine, pour que
les zones s'affichent au bon endroit (décision **D-P25**).

>> Photo tournée | Identification : rotation, zoom, décalage | Redressement dans le cadre de la référence | PatchCore | Zones reportées sur la photo d'origine

### Une politique prudente

Les seuils de PatchCore avaient été mesurés sur des photos **non redressées**. Pour ne pas changer ce qui marchait
déjà, on ne redresse une photo **que si son cadrage diffère nettement** de la référence :
- rotation de plus de **3°**, ou
- taille de la carte dans l'image différente de plus de **10 %**, ou
- centre décalé de plus de **8 %** de l'image,
- ou si **aucun produit** ne reconnaît la photo telle quelle.

### Deux bogues trouvés en route

1. La photo de référence est stockée à une **autre résolution** que les photos (0,72 fois). Mesurée en pixels, la taille
   semblait toujours différente : **toutes** les photos étaient redressées. Correction : mesurer la taille **par rapport
   au cadre** de l'image.
2. En normalisant séparément la largeur et la hauteur, l'angle était déformé : on lisait 19° au lieu de 12°. Correction :
   lire l'angle en pixels. Ce bogue a été trouvé **par un test automatique** écrit pour l'occasion.

### Le premier résultat : 72 cas

Bibliothèque = les 4 photos de référence. Pour chaque produit, une photo d'anomalie et la photo de référence, chacune
sous 9 cadrages (droite, 5°, 12°, 25°, 45°, 90°, 180°, réduite, agrandie…). 72 cas en tout.

| 72 cas (36 anomalies, 36 normales) | sans redressement | avec redressement |
|---|---|---|
| Anomalies jugées (produit reconnu) | 15 / 36 | **36 / 36** |
| Anomalies détectées | 13 / 36 | **34 / 36** |
| Cartes normales jugées CONFORME | 5 / 36 | **35 / 36** |

Très encourageant. Mais un point gênait : les cartes « normales » de ce test étaient **la photo de référence
elle-même**, une image d'entraînement. Le taux de fausses alarmes sur des photos normales **jamais vues** n'était pas
mesuré. Le cours de la partie A vous a appris pourquoi c'est un vrai problème.

:::retenir
- Redresser = utiliser la rotation et le zoom calculés par l'identification pour remettre la photo droite.
- Politique prudente : on ne redresse que si le cadrage diffère nettement.
- Premier test très bon, mais sur des cartes normales déjà vues : il fallait un vrai test.
:::

## Chapitre 27 — Le vrai test : 396 photos jamais vues

### Le défi pratique

Il fallait les photos de la **moitié B** de VisA (jamais utilisées pour régler quoi que ce soit). Elles n'étaient pas sur
le PC, et le GPU de Colab était refusé. Solution :
1. un carnet Colab **sans GPU** (NB12) télécharge VisA, extrait les 396 photos de la moitié B et en fait un zip de 87 Mo ;
2. le zip est rapatrié sur le PC ;
3. un script (`scripts/plat_26_pcba_alignment_halfB.py`) passe chaque photo dans **le vrai code installé**, environ
   80 minutes de calcul.

Anecdote utile : pendant le calcul, l'ouverture d'une autre application a épuisé la mémoire du PC (10 Go), et le calcul a
été arrêté. Le script a alors été rendu **reprenable** : il enregistre chaque photo terminée, et repart de là où il
s'était arrêté. Sur une petite machine, un long calcul doit toujours pouvoir reprendre.

### Le protocole

Chaque photo est analysée de deux façons :
- **telle quelle** (« photo de station ») ;
- **recadrée** au hasard (rotation jusqu'à ±30°, parfois 90/180/270°, zoom de 0,75 à 1,15, luminosité ±20 %).

Et chaque version, **sans** puis **avec** redressement.

### Les résultats

| Moitié B, 396 photos | photos jugées | anomalies détectées | fausses alarmes (normales) |
|---|---|---|---|
| Station, sans redressement | 393 | 81,6 % | **7,5 %** |
| Station, politique installée (80 photos redressées) | 393 | 88,8 % | **14,5 %** |
| Recadrée, sans redressement | 131 | 35,2 % | 26 % |
| Recadrée, avec redressement | **396** | **91,8 %** | **32 %** |

Que lire dans ce tableau ?

- **Bonne nouvelle 1** : sans redressement, le PC retrouve les chiffres de Colab (83 % / 7,5 %). Le code installé est fidèle.
- **Bonne nouvelle 2** : avec le redressement, **toutes** les photos recadrées sont jugées (131 → 396), et 92 % des
  anomalies sont trouvées au lieu de 35 %.
- **Mauvaise nouvelle** : les fausses alarmes. Et surtout, sur les photos de station elles-mêmes, la politique installée
  **double** les fausses alarmes (7,5 % → 14,5 %).

### Produit par produit

| | pcb1 | pcb2 | pcb3 | pcb4 |
|---|---|---|---|---|
| Photos de station : fausses alarmes sans → avec | 6 % → **34 %** | 10 % → 10 % | 10 % → 10 % | 4 % → 4 % |
| Photos de station redressées | 64 sur 98 | 4 | 3 | 9 |
| Photos recadrées et redressées : fausses alarmes | 40 % | **70 %** | 10 % | 8 % |

Le redressement marche **très bien pour pcb3 et pcb4** (aussi bien que sur une photo droite), et **mal pour pcb1 et
pcb2**. Pour pcb1, beaucoup de photos « normales » de la station sont tournées de plus de 3° par rapport à la photo de
référence : elles sont redressées, et ça les rend suspectes.

:::attention
**À ce moment-là, la tentation était forte** : « il suffit de changer la règle des 3° ou de choisir une autre photo de
référence pour pcb1, et le tableau sera meilleur ». Mais choisir une règle **en regardant les résultats de la moitié B**,
c'est régler sur le test : le chiffre obtenu ne voudrait plus rien dire. La bonne démarche : chercher la correction sur
la **moitié A**, puis mesurer **une fois** sur la moitié B.
:::

:::retenir
- Le vrai test (396 photos jamais vues) a confirmé l'intérêt du redressement… et révélé un problème.
- Bon pour pcb3 et pcb4, mauvais pour pcb1 et pcb2 ; sur pcb1, il double même les fausses alarmes des photos normales.
- On ne corrige pas en regardant le test : on corrige sur la moitié A.
:::

## Chapitre 28 — L'essai de correction : des seuils pour photos redressées

### L'idée

Les seuils avaient été choisis sur des photos **non redressées**. Peut-être qu'une photo redressée a simplement des scores
un peu plus hauts (bords recopiés, légère perte de netteté). Si c'est le cas, il suffit de **relever le seuil** pour les
photos redressées.

### Comment c'est fait

1. Un nouveau carnet Colab sans GPU (NB13) récupère les 406 photos de la **moitié A**.
2. Sur le PC, on redresse ces photos (photos de station et recadrages au hasard) et on calcule leurs scores.
3. Pour chaque produit, nouveau seuil = la même règle qu'avant (5 % des photos normales au-dessus), mais calculée sur les
   photos **redressées** de la moitié A.

Nouveaux seuils : pcb1 1,10 → **1,66** ; pcb2 0,95 → **1,77** ; pcb3 1,04 → 1,08 ; pcb4 1,03 → 1,21.

### Le verdict sur la moitié B

| Moitié B | anomalies trouvées (seuils actuels → nouveaux) | fausses alarmes (actuels → nouveaux) |
|---|---|---|
| Photos de station | 88,8 % → 69,9 % | 14,5 % → 8,5 % |
| Photos recadrées | 91,8 % → 44,4 % | 32 % → 3,5 % |
| dont pcb1 / pcb2 | 90 % / 98 % → **10 % / 12 %** | 40 % / 70 % → 4 % / 4 % |
| dont pcb3 / pcb4 | 82 % / 98 % → 74 % / 80 % | 10 % / 8 % → 6 % / 0 % |

Les fausses alarmes baissent bien… mais pour pcb1 et pcb2, on ne trouve plus que **10 à 12 %** des anomalies.

### Pourquoi un seuil ne peut pas corriger ça

:::image
Imaginez deux groupes d'élèves, les grands et les petits, et une toise pour les séparer. Si les deux groupes ont des
tailles bien différentes, il existe une hauteur de toise qui les sépare presque parfaitement. Mais si les deux groupes
ont **à peu près la même taille**, aucune hauteur de toise ne marche : soit vous laissez passer des grands, soit vous
arrêtez des petits. Changer la toise (le **seuil**) ne sert à rien : c'est la **mesure** elle-même (le **score**) qui
ne sépare pas.
:::

C'est exactement ce que dit l'**AUROC** (chapitre 5) des photos redressées de la moitié A : **0,79** pour pcb1 et
**0,69** pour pcb2 (contre 0,91 pour pcb3 et 0,96 pour pcb4). La moitié B donne la même chose (0,79 et 0,72). Pour ces
deux produits, le score d'une photo redressée normale et celui d'une photo redressée anormale se mélangent.

### La décision : ne pas installer

Les nouveaux seuils **n'ont pas été installés**. Raison : pour un outil d'inspection, une fausse alarme coûte une
vérification à l'œil ; une anomalie manquée part chez le client. Passer de 90 % à 10 % d'anomalies trouvées sur pcb1 et
pcb2 serait bien pire que trop de fausses alarmes.

**Conséquence pratique, écrite dans la documentation** : sur une photo **redressée** de pcb1 ou pcb2, une alarme
(« À VÉRIFIER ») est souvent fausse et doit être confirmée à la main. Pour pcb3 et pcb4, le redressement est fiable.

### Ce qui reste possible

- Réapprendre les banques de pcb1 et pcb2 **avec des photos d'apprentissage redressées** (il faut le GPU de Colab).
- Une tolérance de rotation **par produit**, choisie sur la moitié A (pour pcb1, les photos de station sont mieux jugées
  sans redressement).

:::retenir
- Relever le seuil a fait baisser les fausses alarmes, mais a fait rater presque toutes les anomalies de pcb1 et pcb2.
- Quand le score ne sépare pas (AUROC 0,69–0,79), **aucun seuil** ne peut le corriger.
- Décision : ne pas installer, et documenter la limite. Un résultat négatif bien mesuré est un vrai résultat.
:::

:::question
1. Pourquoi une photo tournée de 5° peut-elle faire passer une carte normale pour anormale ?
2. D'où vient la rotation utilisée pour redresser la photo ?
3. Pourquoi le test à 72 cas ne suffisait-il pas pour mesurer les fausses alarmes ?
4. Pourquoi n'a-t-on pas simplement changé la règle des 3° après avoir vu les résultats de la moitié B ?
5. Expliquez avec vos mots pourquoi un nouveau seuil ne pouvait pas réparer pcb1 et pcb2.
:::
