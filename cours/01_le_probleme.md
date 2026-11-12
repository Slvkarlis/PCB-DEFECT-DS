# Chapitre 1 — Le problème : inspecter des circuits imprimés

> **Ce chapitre** pose le décor : ce qu'est un circuit imprimé, ce qu'on cherche, pourquoi c'est difficile, ce qu'a donné votre première tentative, et les hypothèses que tout le projet a mises à l'épreuve.

---

## 1.1 Le circuit imprimé nu (PCB) et assemblé (PCBA)

### Pour un enfant de 10 ans
Un circuit imprimé, c'est une plaque où des routes en cuivre relient les pièces d'un appareil électronique, comme les routes relient les villes sur une carte. Si une route est coupée, ou si deux routes se touchent alors qu'elles ne devraient pas, l'appareil ne marche pas. Avant de poser les pièces, on vérifie les routes. Après les avoir posées, on vérifie que chaque pièce est là, à la bonne place, et bien soudée.

### Pour un adulte de 25 ans
- Un **PCB nu** (*Printed Circuit Board*) est une plaque isolante, généralement de l'époxy-verre FR4, portant des **pistes** et des **pastilles** de cuivre obtenues par gravure chimique, et des **trous** percés pour les composants traversants ou les liaisons entre couches (vias). Un **vernis épargne** (*solder mask*), souvent vert, protège ensuite le cuivre, sauf aux pastilles.
- Une **carte assemblée** (PCBA, *PCB Assembly*) porte les composants soudés.

Les défauts recherchés diffèrent selon l'étape :

| Étape | Défauts typiques | Partie du projet |
|---|---|---|
| PCB nu | piste coupée (*open*), court-circuit (*short*), morsure de souris (*mouse bite*), excroissance (*spur*), cuivre parasite (*spurious copper*), trou manquant ou décentré, rayure, corps étranger | Partie 1 |
| PCBA | composant manquant, décalé, inversé, en trop ; soudure insuffisante, excessive, pont de soudure ; composant fondu ou brûlé ; patte tordue | Partie 2 |

### Quand / Pourquoi / Comment
- **Quand inspecte-t-on ?** Après la gravure (PCB nu), puis après le soudage (PCBA). Les usines utilisent des machines d'**inspection optique automatique** (AOI) : caméras, éclairages contrôlés, algorithmes.
- **Pourquoi l'automatiser ?** Les défauts font souvent quelques dixièmes de millimètre, sur des cartes de plusieurs décimètres carrés : l'œil humain se fatigue et rate.
- **Comment ?** Historiquement, en comparant à une carte de référence ou au fichier de conception. Aujourd'hui, de plus en plus par **apprentissage automatique**. Ce projet compare les deux familles.

---

## 1.2 Votre première tentative et ses 5 problèmes

Vous aviez entraîné **YOLO11n** (le plus petit modèle YOLO11) sur **PKU-Market-PCB** (6 classes), avec les réglages par défaut : chaque photo réduite à 640 pixels de côté. Vous aviez constaté :

1. **La taille des images d'entrée change fortement les détections.**
2. **Le jeu de données est de mauvaise qualité** : défauts synthétiques, peu de cartes différentes.
3. **Le modèle ne fonctionne que sur ce type de PCB** : aucune généralisation.
4. **Beaucoup de faux négatifs** : des défauts manqués.
5. **Beaucoup de bruit** : des fausses alarmes.

### Vos hypothèses (à vérifier, pas à supposer)
- (1) et (4) viendraient de l'**« effondrement de résolution »** : une photo de ~3 000 px réduite à 640 px rend les défauts minuscules.
- (3) viendrait du **manque de diversité des cartes**.
- (5) viendrait du **manque d'exemples négatifs** (zones sans défaut) et de **labels incohérents**.

Le fil rouge du projet est de **tester chaque hypothèse par une expérience**. Le cours suit l'ordre réel du travail. Chaque fois qu'une expérience confirme ou contredit une hypothèse, c'est signalé par ✅ ou ⚠.

---

## 1.3 Les objectifs fixés

**Partie 1 (PCB nus).** Un détecteur qui :
- fonctionne **quelle que soit la taille de l'image** ;
- **généralise** à des cartes jamais vues ;
- **privilégie le rappel**, car rater un défaut coûte plus cher qu'une fausse alarme ;
- tourne en inférence sur un **PC ordinaire** (CPU).

**Partie 2 (PCBA).** Comparer puis combiner trois approches : détection **supervisée**, détection d'**anomalies non supervisée**, et **comparaison à une carte de référence**.

---

## 1.4 Comment lire la suite

| Chapitre | Sujet | Ce qu'il apporte au suivant |
|---|---|---|
| 2 | ce qu'est une image | la notion de pixel et de taille apparente, base du problème d'échelle |
| 3 | réseaux convolutifs | l'outil qui apprend des motifs ; les grilles P3/P4/P5 |
| 4 | détection et YOLO | le détecteur, ses boîtes et ses scores |
| 5 | les métriques | de quoi tester les hypothèses |
| 6 | l'audit des données | ce que les données permettent, et leurs pièges |
| 7 | taxonomie et nettoyage | un vocabulaire commun aux sources |
| 8 | échelle et tuilage | la réponse au problème (1) et (4) |
| 9 | entraînement et ablations | ce qui aide vraiment, une variable à la fois |
| 10 | erreurs, généralisation, adaptation | la chasse aux erreurs, et la réponse au problème (3) : adapter le modèle à chaque station |
| 11 | inférence en production | SAHI, seuils par classe, ONNX, démo |
| 12 | anomalies (PatchCore, DINOv2) | Partie 2 : apprendre seulement le « normal » |
| 13 | supervisé et référence | Partie 2 : les deux autres approches |
| 14 | système combiné | Partie 2 : unir les trois approches |
| 15 | bilan | les 5 problèmes un par un, les limites, les pistes |
| 16 | glossaire | tous les termes |
| 17 | guide du code | chaque fichier, son rôle, son enchaînement |

## Lien avec la suite
Pour comprendre pourquoi « la taille de l'image change les détections », il faut commencer par ce qu'est une image pour un ordinateur : chapitre 2.
