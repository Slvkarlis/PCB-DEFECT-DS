# Chapitre 13 — Partie 2 : la détection supervisée et la comparaison à une référence

> **D'où l'on vient.** La détection d'anomalies (chapitre 12) n'a besoin que de cartes normales, mais ne nomme rien. Ce chapitre présente les deux autres approches de la Partie 2. Elles sont évaluées sur **exactement les mêmes images** (la moitié B du test VisA) et avec **les mêmes métriques**, pour que la comparaison soit honnête.

---

## 13.1 La détection supervisée, réutilisant le pipeline de la Partie 1

### Pour un enfant de 10 ans
C'est comme en Partie 1 : on montre au programme des cartes où un adulte a colorié les défauts, et il apprend à colorier lui-même. Sauf qu'ici on colorie la forme exacte du défaut, pas juste un rectangle autour.

### Pour un adulte de 25 ans
VisA fournit, pour chaque image défectueuse, un **masque** pixel par pixel. On peut donc entraîner une **segmentation d'instances** (YOLO11s-seg), qui prédit pour chaque défaut une boîte et un masque. Tout le pipeline de la Partie 1 est réutilisé :
- **même format commun** : `ImageRecord`, avec un lecteur `src/pcbdet/data/sources/visa.py` ;
- **même tuilage** : mise à l'échelle × 0,75, puis tuiles de 640 px avec 20 % de chevauchement (`tile_starts`, gris `GRAY`) ;
- **même entraînement piloté par config** (`configs/experiments/E110_visa_seg_yolo11s.yaml`, `scripts/train.py`) ;
- chaque région du masque devient un **polygone** YOLO-seg (`cv2.findContours`) dans chaque tuile.

**Données honnêtes.** Seule la **moitié A** des images de test sert à l'entraîner, à raison de 80 % pour l'entraînement et 20 % pour la validation. On y ajoute 400 cartes normales comme négatifs. La moitié B reste vierge pour la comparaison finale. Cela représente ~200 cartes défectueuses pour 4 types de cartes. C'est **très peu**, et c'est volontaire : c'est la situation réaliste d'une ligne qui démarre.

### Quand / Pourquoi / Comment
- **Quand ?** Quand on dispose d'exemples annotés de chaque défaut à attraper, et que ces défauts se répètent.
- **Pourquoi ?** C'est la seule approche qui **nomme** le défaut et qui apprend à **ignorer** les variations normales (reflets, sérigraphie) qu'on lui a montrées.
- **Comment ?** À l'inférence, `src/pcbdet/pcba/supervised.py` reproduit le tuilage. Il colle le masque de chaque instance, pondéré par sa confiance, dans une carte de l'image entière : on obtient un **score par image** et une **carte**, comme pour PatchCore.

**Résultats d'E110 sur la moitié B** (seuil réglé sur la partie de A que le modèle n'a pas vue, pour viser 95 % de rappel) :

| Catégorie | I-AUROC | PRO | Anomalies trouvées | Cartes saines en alarme |
|---|---|---|---|---|
| pcb1 | 0,981 | 0,62 | 96 % | 20 % |
| pcb2 | 0,971 | 0,66 | 96 % | 16 % |
| pcb3 | 0,987 | 0,79 | 98 % | 10 % |
| pcb4 | 0,996 | 0,79 | 100 % | 16 % |
| **moyenne** | **0,984** | **0,72** | **97,4 %** | **15,5 %** |

Avec seulement ≈ 160 cartes défectueuses pour apprendre, le supervisé **trie les cartes presque aussi bien que PatchCore** (0,984 contre 0,987) et **trouve plus d'anomalies**. En revanche, il délimite moins bien leur forme (PRO 0,72 contre 0,94) et déclenche une alarme sur 3 fois plus de cartes saines. Il a vu peu d'exemples de chaque variation normale.

### Les joints de soudure : deux briques ouvertes

Les jeux PCBA de soudure les plus riches sont fermés (O004). Nous avons donc testé deux jeux ouverts plus modestes :
- **E111, localisation des joints** (YOLO11s, 1 classe, 1 095 images AOI). Validation 0,99 en mAP50, mais **0,86 en test** : rappel 0,98, précision 0,83.
- **E112, classification d'un joint** (YOLO11s-cls, 5 classes : normal, excès, manque, composant décalé, court-circuit). 99,8 % de bonnes réponses en test.

**Contrôle des doublons** (`scripts/p2_14_leakage_check.py`) :
- **E112.** 7,5 % des vignettes de test étaient des **copies exactes** de vignettes d'entraînement. Le découpage aléatoire ne pouvait pas le voir. Une fois ces copies retirées, le score ne change pas, mais les classes rares ne comptent plus que 4 à 25 exemples en test.
- **E111.** 40 % des images de test montrent la même zone de carte qu'une image d'entraînement, capturée à un autre moment. Le score est le même sur ces images et sur les autres.
- En revanche, la validation (1 session de capture) surestimait nettement le test (2 sessions). **Avec si peu de cartes, le chiffre dépend surtout de la carte tirée.**

---

## 13.2 La comparaison à une référence (« carte dorée »)

### Pour un enfant de 10 ans
C'est le jeu des 7 différences. On pose la photo de la carte à vérifier sur la photo d'une carte parfaite, bien alignées, et on regarde ce qui change. Une pièce qui manque, un trou en trop : ça saute aux yeux.

### Pour un adulte de 25 ans
C'est la méthode historique des machines AOI. Elle se déroule en trois étapes.

**1. Le recalage** (`src/pcbdet/reference/registration.py`). La carte à vérifier n'est jamais exactement à la même place que la référence : elle est décalée de quelques pixels et tournée d'une fraction de degré. On procède en deux temps.
- **Grossier** : on détecte des **points-clés** ORB (coins, petits motifs reconnaissables) dans les deux images et on les apparie. **RANSAC** estime ensuite la transformation (translation, rotation, échelle) en **ignorant les appariements aberrants**, et donc aussi les défauts.
- **Fin** : **ECC** ajuste la transformation au dixième de pixel près, en maximisant la corrélation entre les deux images.

**2. La carte dorée et sa dispersion** (`src/pcbdet/reference/compare.py`). Au lieu d'une seule carte de référence, on recale 25 cartes normales et on prend, pixel par pixel, la **médiane**. Elle efface le bruit, la poussière et les reflets ponctuels. On mesure aussi la **dispersion normale** de chaque pixel, son MAD (écart absolu médian). Les zones qui varient naturellement (bords de composants, soudures brillantes) seront moins sensibles. Les zones stables (substrat, sérigraphie) le seront davantage.

**3. La différence normalisée.** Carte d'anomalie = |image recalée − dorée| ÷ (dispersion + ε), calculée en couleur Lab, puis lissée.

### Contrôles par composant : manquant, décalé, retourné
Sur la carte dorée, on repère les **composants**, c'est-à-dire les zones qui diffèrent de la couleur dominante de la carte. *En pratique, ce repérage automatique n'a trouvé aucune zone sur VisA : la couleur dominante n'y correspond pas à la carte nue. Nous avons donc dessiné les zones des composants à la main sur pcb4, comme on le ferait une fois pour toutes lors de la programmation d'une machine AOI.* Pour chacun, on compare la zone correspondante de l'image recalée :
- **présence** : la corrélation normalisée avec la référence. Si elle est faible, le composant est **manquant** ;
- **décalage** : on cherche la meilleure correspondance dans une fenêtre autour de la position attendue. Si elle est à plus de 4 px, le composant est **décalé** ;
- **rotation de 180°** : si le motif de référence **retourné** correspond mieux que le motif normal, le composant est **inversé**, avec une polarité erronée.

VisA ne contient pas de composant inversé. Nous avons donc aussi créé des défauts **synthétiques contrôlés** (effacer, décaler ou retourner un composant d'une carte normale) pour vérifier chaque contrôle avec une vérité connue. Cette évaluation est **clairement séparée** de celle sur les vraies anomalies.

### Quand / Pourquoi / Comment
- **Quand ?** Quand on dispose d'une référence parfaite **de la même carte**, ce qui est le cas en production de série, et que les prises de vue sont reproductibles.
- **Pourquoi ?** Elle n'apprend rien et trouve toute différence, même d'un type jamais vu. Sur les cartes nues, elle retrouve 98,4 % des défauts PKU (expérience E050). Mais c'est surtout parce que ces défauts sont **collés numériquement** sur la photo de référence (chapitre 6).
- **Limites.** Elle est inutilisable sur une carte de conception nouvelle sans sa référence. Elle est sensible à tout ce qui change sans être un défaut : éclairage, couleur de lot, légère variation de position d'un composant tolérée.

**Résultats d'E120 (test officiel VisA) :**

| | pcb1 | pcb2 | pcb3 | pcb4 | moyenne |
|---|---|---|---|---|---|
| I-AUROC | 0,78 | 0,91 | 0,69 | 0,87 | **0,81** |
| PRO | 0,73 | 0,68 | 0,75 | 0,53 | — |

Sur la moitié B, avec un seuil réglé pour 95 % de rappel, la référence trouve 94,5 % des anomalies, mais **69 % des cartes saines déclenchent une alarme**.

**Pourquoi un tel écart avec PKU (98,4 %) ?** Le recalage est bon (corrélation médiane de 0,89 à 0,94). Le problème est ailleurs : sur de vraies photos, deux cartes saines **ne sont jamais identiques au pixel près**. Reflets, teinte du vernis et position fine des composants varient. Sur PKU, la « carte défectueuse » était la même photo que la référence, avec un défaut collé : le cas idéal, qui n'existe pas en production.

**Contrôles de composants** (pcb4, zones dessinées à la main, défauts synthétiques contrôlés) :
- composant **effacé** : détecté 30 fois sur 30 ;
- composant **décalé** : 28 sur 30 ;
- **aucune fausse alarme** sur 29 cartes saines sur 30 ;
- composant **retourné** : signalé comme anormal 28 fois sur 30, mais reconnu comme « inversé » 4 fois sur 30 seulement. Les petits composants passifs sont presque symétriques.

Sur les vraies anomalies de type composant de VisA, 47 sur 73 sont touchées.

**À retenir :** la comparaison à une référence n'est pas un bon détecteur général sur photo réelle. En revanche, c'est une **règle métier** précieuse pour des questions ciblées (« ce composant est-il là ? »), à condition de définir les zones une fois.

---

## Lien avec la suite
Nous avons maintenant trois approches qui voient le problème différemment :
- la **référence** voit toute différence avec la carte dorée ;
- les **anomalies** voient tout ce qui n'est pas normal ;
- le **supervisé** voit les défauts qu'on lui a appris.

Chacune a ses angles morts. La question naturelle est : **ensemble, font-elles mieux** ? Chapitre 14.
