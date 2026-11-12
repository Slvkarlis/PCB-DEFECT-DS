# Chapitre 14 — Partie 2 : unir les trois approches

> **D'où l'on vient.** Trois approches, trois angles morts (chapitres 12 et 13) :
> - les **anomalies** (PatchCore) n'ont besoin que de cartes normales, mais ne nomment rien ;
> - le **supervisé** nomme les défauts, mais a besoin d'exemples annotés ;
> - la **référence** voit toute différence, y compris les variations normales.
>
> Ce chapitre les compare sur les mêmes images, puis les combine.

---

## 14.1 Une comparaison honnête

### Pour un enfant de 10 ans
Pour savoir qui court le plus vite, on fait courir tout le monde sur la même piste, le même jour, avec le même chronomètre. Et on ne laisse personne s'entraîner sur la piste de la finale.

### Pour un adulte de 25 ans
Le protocole a été fixé à l'avance (JOURNAL D011). Le test officiel VisA de chaque carte est coupé en deux moitiés, avec les mêmes proportions de chaque type d'anomalie.
- **Moitié A** : tout ce qui se règle. On y entraîne le supervisé, on y choisit les seuils et on y apprend la fusion.
- **Moitié B** : la comparaison finale. Rien n'y est réglé. Elle compte 196 cartes défectueuses et 200 cartes normales.

**Un biais corrigé en cours de route.** Le supervisé a appris sur 80 % de la moitié A. Sur ces images, ses scores sont donc flatteurs, et des seuils réglés dessus seraient trop optimistes. Les seuils et les poids de fusion sont donc réglés **uniquement sur les 82 images de A que le supervisé n'a jamais vues**. Ce genre de fuite discrète est la cause la plus fréquente de résultats trop beaux.

Pour chaque méthode, on fixe un seuil qui vise 95 % de rappel sur cette partie de A, puis on le reporte tel quel sur B.

---

## 14.2 Les trois approches seules (moitié B)

| Méthode | Tri des cartes (I-AUROC) | Localisation (PRO) | Anomalies trouvées | Cartes normales en alarme |
|---|---|---|---|---|
| Anomalies (PatchCore 512 px, E101) | 0,987 | **0,935** | 88,8 % | **4,5 %** |
| Supervisé (YOLO11s-seg, E110) | 0,984 | 0,72 | **97,4 %** | 15,5 % |
| Référence (E120) | 0,796 | 0,65 | 94,5 % | 69 % |

**Lecture :**
- PatchCore et le supervisé trient les cartes aussi bien l'un que l'autre. Leurs défauts sont en revanche opposés : PatchCore rate plus d'anomalies, le supervisé sonne plus souvent pour rien.
- La référence trouve beaucoup d'anomalies, mais au prix d'une alarme sur 7 cartes normales sur 10. Seule, elle est inutilisable sur photo réelle.

---

## 14.3 Combiner

### Pour un enfant de 10 ans
Trois amis regardent la même carte. L'un a l'œil pour ce qui est bizarre, l'autre connaît par cœur les défauts déjà vus, le troisième compare avec une carte modèle. Si on écoute surtout les deux premiers, et qu'on fait la moyenne de leurs avis, on se trompe moins qu'avec un seul.

### Pour un adulte de 25 ans
`scripts/p2_13_fusion.py` ramène d'abord les scores des trois méthodes sur une même échelle. Chaque score est **standardisé** : on lui retire la moyenne des scores des cartes normales de A, puis on le divise par leur écart-type. Un score de 3 veut alors dire « 3 écarts-types au-dessus d'une carte normale », quelle que soit la méthode. On essaie ensuite plusieurs façons de combiner :

| Combinaison | I-AUROC | Anomalies trouvées | Cartes normales en alarme |
|---|---|---|---|
| **Anomalies + supervisé (moyenne)** | **0,997** | **95,4 %** | **7,5 %** |
| Les trois (moyenne) | 0,997 | 95,9 % | 8,5 % |
| Les trois (maximum) | 0,995 | 94,9 % | 11 % |
| Régression logistique apprise sur A | 0,997 | 94,4 % | 6,5 % |
| Alarme si l'une des trois sonne (« OU ») | — | 100 % | 71 % |

**La simple moyenne de PatchCore et du supervisé est le meilleur compromis** :
- elle trouve presque autant d'anomalies que le supervisé (95,4 % contre 97,4 %) ;
- elle sonne deux fois moins sur des cartes normales (7,5 % contre 15,5 %) ;
- son tri dépasse celui de chaque méthode seule (0,997).

Ajouter la référence n'apporte rien. La régression logistique fait jeu égal, mais avec 82 images pour l'apprendre, une règle sans paramètre est plus sûre.

**Complémentarité.** Chaque anomalie de B est trouvée par au moins une méthode. C'est pour cela que la règle « OU » atteint 100 %, mais au prix de 71 % de fausses alarmes.

### Par carte et par type

| Carte | Anomalies trouvées | Cartes normales en alarme |
|---|---|---|
| pcb1 | 92 % | 0 % |
| pcb2 | 98 % | 16 % |
| pcb3 | 92 % | 0 % |
| pcb4 | 100 % | 14 % |

| Type d'anomalie | Nombre | Anomalies seules | Supervisé seul | Combinaison |
|---|---|---|---|---|
| fondu | 76 | 87 % | 99 % | 96 % |
| **composant manquant** | 44 | 80 % | 91 % | **86 %** |
| rayure | 39 | 87 % | 97 % | 95 % |
| patte tordue | 24 | 96 % | 100 % | 100 % |
| saleté | 21 | 100 % | 100 % | 100 % |
| composant en trop | 15 | 100 % | 100 % | 100 % |
| endommagé, brûlé, mal placé | 20 | 100 % | 100 % | 100 % |

« Composant manquant » reste le type le plus difficile. Une absence ne produit qu'un faible signal visuel : on voit la pastille nue, qui ressemble à beaucoup d'autres pastilles nues normales. C'est précisément là que la référence, avec des zones de composants définies une fois, peut servir de **règle métier ciblée** (chapitre 13 : 30 composants effacés sur 30 détectés sur pcb4).

---

## 14.4 Ce qu'on recommande pour une ligne réelle

| Phase | Ce qu'on a | Ce qu'on déploie |
|---|---|---|
| Jour 1, nouvelle carte | quelques centaines de cartes normales | **PatchCore à 512 px**. Seuil fixé pour ≈ 5 % de fausses alarmes, sans aucun défaut (chapitre 12). |
| Après quelques semaines | quelques dizaines de défauts annotés | Ajouter le **supervisé** et faire la **moyenne** des scores. Le supervisé nomme aussi le type. |
| Composants critiques | la nomenclature et la position des composants | Contrôles de **présence et de décalage** par référence, sur des zones définies une fois |

**Limites à garder en tête :**
- VisA est un jeu de laboratoire, avec un éclairage contrôlé et des anomalies souvent faites à la main ;
- la moitié B ne compte qu'environ 50 anomalies par carte, donc un point de pourcentage, c'est une carte ;
- sur une vraie ligne, l'écart de domaine du chapitre 10 frappera surtout le supervisé. PatchCore, lui, se réajuste en quelques minutes sur les cartes normales de la station.

---

## Lien avec la suite
Les deux parties sont terminées. Le chapitre 15 reprend vos 5 problèmes de départ un par un : ce qu'on a mesuré, ce qui est résolu, ce qui ne l'est pas, et ce qu'on a appris en chemin.
