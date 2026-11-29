# Partie C — Partie 2 du projet : les cartes assemblées

## Chapitre 13 — Trois façons de trouver un défaut

Sur une carte assemblée, les défauts sont très variés : un composant qui manque, une patte tordue, une trace de
brûlure, une rayure, de la saleté… Il est impossible d'avoir des exemples annotés de **tous** les défauts possibles.
Le projet a donc comparé trois façons de faire.

:::image
Imaginez trois gardiens d'un musée :
- le premier **connaît par cœur la salle normale** et remarque tout ce qui a changé, même s'il n'a jamais vu ce changement avant (**anomalie**) ;
- le deuxième a appris, avec des photos, à reconnaître **les vols et les dégradations déjà vus** (**supervisé**) ;
- le troisième **compare** chaque soir la salle à une photo prise le premier jour (**référence**).
:::

| Méthode | Ce qu'elle apprend | Avantage | Inconvénient |
|---|---|---|---|
| **Anomalie** (PatchCore) | seulement des cartes **normales** | marche dès le premier jour sur une nouvelle carte, trouve des défauts jamais vus | dit **où** c'est anormal, pas **quoi** |
| **Supervisé** (YOLO-seg) | des défauts **annotés** | nomme le type de défaut, trouve beaucoup | il faut des dizaines de défauts annotés ; écart de domaine |
| **Référence** | une carte parfaite | aucun apprentissage | sensible aux reflets et aux petits décalages normaux |

### Les données : VisA

Le jeu **VisA** contient 4 types de cartes assemblées, appelés **pcb1, pcb2, pcb3 et pcb4**. Pour chacun : environ
900 photos de cartes normales pour apprendre, et un test d'environ 100 cartes normales et 100 cartes anormales, avec la
zone du défaut dessinée au pixel près.

![Les types d'anomalies de VisA : composant fondu, manquant, rayure, patte tordue, saleté…](reports/figures/p2_visa_anomaly_types.jpg)

Les défauts sont petits : 0,2 à 0,9 % de la surface de l'image. C'est le même problème de taille apparente qu'en partie 1.

### Un protocole honnête : les moitiés A et B

Le test officiel de chaque carte a été coupé en **deux moitiés** (D011) :
- la **moitié A** sert à régler : choisir les seuils, entraîner le supervisé, apprendre la combinaison ;
- la **moitié B** sert seulement à **mesurer**. Rien n'y est jamais réglé.

Retenez bien ces deux moitiés : elles reviennent à la toute fin du cours, dans l'histoire du redressement.

:::retenir
- Trois méthodes : anomalie (apprend le normal), supervisé (apprend les défauts), référence (compare).
- Données : VisA, 4 cartes (pcb1 à pcb4).
- Moitié A pour régler, moitié B pour mesurer. Jamais l'inverse.
:::

## Chapitre 14 — PatchCore expliqué simplement

PatchCore est la méthode qui sera utilisée ensuite dans la plateforme. Il faut bien la comprendre.

:::image
Prenez un **puzzle** d'une carte normale. Vous gardez dans une boîte un échantillon de toutes les pièces possibles des
cartes normales. Quand une nouvelle carte arrive, vous la découpez aussi en pièces, et pour chaque pièce vous cherchez
la pièce **la plus ressemblante** dans votre boîte. Si une pièce ne ressemble à **aucune** pièce de la boîte, c'est
qu'il y a quelque chose d'anormal à cet endroit.
:::

### Les étapes

>> Photo de la carte | Réseau pré-entraîné : description de chaque petit carré | Comparaison avec la banque de carrés normaux | Distance au plus proche | Score + carte de chaleur

1. **Décrire chaque petit carré de l'image.** On utilise un réseau déjà entraîné sur des millions de photos ordinaires
   (**WideResNet50**, entraîné sur ImageNet). On ne le réentraîne pas : on s'en sert juste pour transformer chaque petit
   carré de l'image (un **patch**) en une liste de nombres qui résume « à quoi il ressemble ».
2. **Construire la banque mémoire.** On fait ça pour toutes les photos normales d'entraînement et on garde ces
   descriptions dans une **banque**.
3. **Réduire la banque (coreset).** La banque complète est énorme. On garde seulement un échantillon bien réparti qui
   couvre toute la variété : c'est le **coreset**. Le projet a comparé 10 % et 1 % (chapitre 20).
4. **Juger une nouvelle carte.** Pour chaque patch de la nouvelle photo, on cherche le patch le plus proche dans la
   banque et on mesure la **distance**. Petite distance = normal. Grande distance = jamais vu = anormal.
5. **Score et carte de chaleur.** Le score de la carte est la plus grande distance trouvée. En coloriant chaque patch
   selon sa distance, on obtient une **carte de chaleur** : les zones rouges sont les zones suspectes.

### Ce que PatchCore ne sait pas faire

- Il dit **où** la carte diffère du normal, pas **ce que c'est** : un reflet ou une poussière peuvent aussi « chauffer ».
- Il ne connaît **qu'un produit à la fois** : la banque de pcb1 ne contient que des morceaux de pcb1. Sur une carte pcb3,
  tout paraîtrait anormal. Il faut donc d'abord **reconnaître le produit**.
- Il ne connaît que le **cadrage** de ses photos d'apprentissage. Retenez ce point : c'est toute l'histoire de la partie E.

### Les résultats de la partie 2

| Expérience | Méthode | AUROC moyen (test officiel) |
|---|---|---|
| E100 | PatchCore, images de 256 px | 0,964 |
| E102 | DINOv2 (un autre réseau) + plus proches voisins, 448 px | 0,965 |
| **E101** | **PatchCore, images de 512 px** | **0,989** |

Doubler la résolution est le seul réglage qui compte vraiment. C'est **la même leçon qu'en partie 1** : la taille
apparente des défauts décide de tout.

:::retenir
- PatchCore n'apprend que du normal : il garde une banque de « morceaux normaux » et mesure les distances.
- Score = la plus grande distance ; carte de chaleur = où c'est anormal.
- Il faut reconnaître le produit d'abord, et la photo doit être cadrée comme à l'apprentissage.
- AUROC 0,989 à 512 px : excellent tri des cartes.
:::

## Chapitre 15 — Supervisé, référence, et la combinaison

### Le supervisé

Un **YOLO11s-seg** (un YOLO qui dessine aussi la forme du défaut) a été entraîné sur les défauts annotés de la moitié A
de VisA (E110). Il trouve beaucoup d'anomalies (97,4 %) mais déclenche aussi plus d'alarmes sur des cartes normales
(15,5 %). Deux autres essais portaient sur les **joints de soudure** (E111, E112), avec de petits jeux publics.

### La référence

On recale la carte sur une photo de carte normale (on la superpose au mieux), puis on calcule la différence (E120).
Le recalage marche bien, mais les petites variations **normales** (reflets, couleur, position fine des composants)
créent de grosses différences : **69 %** des cartes normales déclenchent une alarme. Inutilisable seule.

### La combinaison

Sur la moitié B (196 anomalies, 200 cartes normales), seuils réglés sur la moitié A :

| Méthode | AUROC | Anomalies trouvées | Cartes normales en alarme |
|---|---|---|---|
| Anomalie seule (PatchCore 512 px) | 0,987 | 88,8 % | **4,5 %** |
| Supervisé seul (YOLO11s-seg) | 0,984 | **97,4 %** | 15,5 % |
| Référence seule | 0,796 | 94,5 % | 69 % |
| **Anomalie + supervisé** (moyenne des scores) | **0,997** | **95,4 %** | **7,5 %** |

Chaque anomalie de la moitié B est trouvée par au moins une méthode. Le type le plus difficile reste « composant
manquant » : une **absence** donne peu de signal visuel.

**Recommandation de la partie 2** : combiner PatchCore et le supervisé. PatchCore peut démarrer dès le premier jour
(il n'a besoin que de cartes normales) ; le supervisé s'ajoute quand on a des défauts annotés.

:::attention
VisA est un jeu de **laboratoire** : 4 cartes, éclairage contrôlé, défauts souvent créés à la main. Sur une vraie ligne
de production, l'écart de domaine vu en partie 1 s'appliquera aussi. Et la moitié B est petite : environ 50 cartes par
catégorie, donc 1 point de pourcentage ≈ 1 carte.
:::

:::retenir
- Anomalie + supervisé : 95,4 % des anomalies trouvées, 7,5 % de cartes normales en alarme.
- La référence seule fait trop de fausses alarmes sur de vraies photos.
- Ces résultats viennent d'un jeu de laboratoire : prudence avant de les promettre sur une vraie ligne.
:::

:::question
1. Pourquoi PatchCore peut-il fonctionner sans aucun exemple de défaut ?
2. Que se passerait-il si on donnait une photo de pcb3 à la banque de pcb1 ?
3. Pourquoi a-t-on coupé le test en deux moitiés A et B ?
4. Pourquoi la comparaison à une référence fait-elle autant de fausses alarmes sur de vraies photos ?
:::
