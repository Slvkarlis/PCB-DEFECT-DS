# Chapitre 15 — Bilan : vos 5 problèmes, un par un

> **D'où l'on vient.** Le projet a commencé par 5 problèmes constatés sur votre première tentative, et par 3 hypothèses pour les expliquer (chapitre 1). Ce chapitre reprend chacun : ce qu'on a mesuré, ce qui est résolu, ce qui ne l'est pas. Il rassemble ensuite les leçons qui valent au-delà de ce projet.

---

## 15.1 Les 5 problèmes

### (1) « La taille de l'image change les détections » — ✅ résolu

**Hypothèse de départ :** l'« effondrement de résolution ». Une photo de 3 000 px réduite à 640 px rend les défauts minuscules.

**Ce qu'on a mesuré (chapitre 8) :**
- Avec la première tentative, les mêmes défauts sont trouvés à 0,7 % dans un recadrage de 640 px, et à 88 % dans la photo entière.
- Avec le pipeline tuilé à échelle fixe, on obtient 90 à 92 %, quelle que soit la taille de l'image.

⚠ **Nuance sur l'hypothèse.** La cause principale n'est pas la perte de détails, mais le **changement d'échelle apparente** entre l'entraînement et l'utilisation. Un détecteur ne fonctionne qu'à l'échelle où il a appris. Lui donner **plus** de pixels peut lui faire trouver **moins** de défauts : 0,875 à 640 px, 0,06 à 2 560 px.

**La réponse :** normaliser l'échelle pour que les défauts aient toujours la même taille apparente, puis découper en tuiles. Le facteur d'échelle se **calibre une fois par station**. L'estimer image par image n'est pas fiable.

### (2) « Le jeu de données est de mauvaise qualité » — ✅ diagnostiqué et contourné

**Ce qu'on a trouvé (chapitres 6 et 7) :**
- **PKU** : toutes les photos d'une même carte sont **la même photo**, avec un défaut collé numériquement. Il n'y a que 10 cartes. Un découpage aléatoire met en test des photos déjà vues : c'est ce qui explique les ≈ 99 % publiés.
- **DeepPCB** : le découpage officiel mélange les cartes.
- **DsPCBSD+** : pas d'identifiant de carte, et des défauts minuscules aux contours flous.
- **Jeux de soudure ouverts** (Partie 2) : 7,5 % de copies exactes entre l'entraînement et le test d'E112. Un contrôle de doublons s'impose **pour chaque jeu**, même quand le découpage semble propre.

**La réponse :**
- 4 sources réunies dans une taxonomie commune de 11 classes ;
- un découpage **par carte** et par source, avec 0 quasi-doublon entre l'entraînement et le test ;
- des scores toujours rapportés **par source**, jamais seulement fusionnés.

**Ce qui reste :** sur DsPCBSD+, le test mesure des *zones* jamais vues, pas forcément des *cartes* jamais vues.

### (3) « Le modèle ne fonctionne que sur ce type de PCB » — ✅ avec adaptation, ⚠ pas sans

**Hypothèse de départ :** un manque de diversité des cartes, donc plus de sources variées devraient suffire.

⚠ **Contradiction.** Même entraîné sur 3 sources, le modèle échoue sur une source qu'il n'a jamais vue : 9 à 25 % des défauts trouvés en LOSO, 2 % sur PCB-Defect (chapitre 10). Les augmentations de couleur fortes n'y changent rien. C'est un **écart de domaine** : caméra, éclairage, procédé et type de carte changent ensemble.

**La réponse :** l'**adaptation par station**. On annote quelques images de la nouvelle station et on réentraîne brièvement le modèle :

| Images annotées | 0 | 5 | 10 | 25 | 53 |
|---|---|---|---|---|---|
| Défauts trouvés, bonne boîte | 2 % | 60 % | 71 % | 79 % | 84 % |
| Fausses alarmes par image | 9,3 | 3,6 | 1,6 | 1,3 | 1,1 |

**Ce qui reste :**
- le modèle adapté perd 1 à 5 points sur les anciennes sources, d'où un modèle par station ;
- un type de défaut jamais vu (« pastille manquante ») n'est pas trouvé. Il faut l'annoter.

**En Partie 2,** PatchCore contourne en partie le problème : il n'apprend que sur des cartes normales, qu'on a dès le premier jour.

### (4) « Beaucoup de faux négatifs » — ✅ en grande partie, ⚠ sauf les défauts minuscules

**Sur les mêmes photos PKU de test :** la première tentative trouvait 87,5 % des défauts avec une bonne boîte, le pipeline final en trouve **96,6 %**.

**Sur les trois sources :** 85 % des défauts sont trouvés avec une bonne boîte, et 90 % à peu près au bon endroit. Les contributions :
- l'échelle et le tuilage (chapitre 8) ;
- les seuils par classe, réglés pour 90 % de rappel en validation (chapitre 11) ;
- la correction de **notre** bogue de fusion des tuiles : +12 points (chapitre 11).

**Ce qui reste :**
- les défauts de moins de 16 px (surtout DsPCBSD+) : 50 % seulement ;
- l'éperon (76 %), la rayure (64 %) et le corps étranger sur cuivre (62 %).

Une tête P2 et un modèle plus gros n'aident pas. RT-DETR aide (72 % des défauts minuscules contre 47 %), mais il triple les fausses alarmes. C'est une option de « mode haut rappel ».

### (5) « Beaucoup de bruit » — ✅ résolu

**Hypothèse de départ :** le manque d'exemples négatifs et des labels incohérents.

✅ **Confirmée pour les négatifs.**

| Cartes saines à l'entraînement | aucune | 15 % | toutes |
|---|---|---|---|
| Cartes saines en alarme (validation) | 61 % | 20 % | **3 à 7 %** |

Cela ne coûte aucun défaut trouvé. C'est le levier le plus net de tout le projet (chapitre 9).

**Sur les mêmes photos PKU :** les fausses alarmes passent de 5,8 à 1,3 par photo, et les alarmes justes de 43 % à 79 %.

**Labels incohérents :** ils sont réels, mais secondaires. Les fausses alarmes les plus sûres restantes sont surtout des erreurs **recopiées** (une même confusion sur des photos d'une même carte) et des cas **ambigus** (un trou « un peu » décentré).

---

## 15.2 Les leçons qui valent au-delà de ce projet

1. **Les données battent l'architecture.** Sur une dizaine de variantes, une seule idée a vraiment compté : montrer au modèle des cartes saines. La taille du modèle, la tête P2, YOLO26 ou RT-DETR et les augmentations restent dans le bruit ou changent le compromis, pas le niveau.
2. **Mesurer le bruit avant de comparer.** Trois graines d'une même recette varient de ±0,5 à ±1 point. Une différence plus petite ne prouve rien.
3. **Regarder les images, pas seulement les scores.** Notre bogue de fusion a coûté 12 points de rappel et fait accuser à tort les annotations de DsPCBSD+ et le modèle RT-DETR. Il n'est apparu qu'en affichant les boîtes. Un score bas dit *que* quelque chose ne va pas, jamais *pourquoi*.
4. **Fixer les règles avant de voir le résultat.** Le test PCB-Defect (D010) et le protocole d'adaptation (D015) ont été écrits avant les mesures, critère de succès compris. C'est ce qui permet de dire honnêtement « critère atteint en partie ».
5. **Le test qui compte est celui qui ressemble à l'usage.** Une carte jamais vue d'une source connue donne 85 %. Une station jamais vue donne 2 %. Un score sur « des images de test » ne dit rien tant qu'on ne sait pas **en quoi** elles sont nouvelles.
6. **Se méfier des chiffres trop beaux.** 99 % sur PKU, 0,99 en validation pour E111 (0,86 en test) : à chaque fois, l'explication était dans les données, pas dans le modèle.

---

## 15.3 Pistes pour la suite

| Piste | Pour quel problème | Effort | Gain attendu |
|---|---|---|---|
| Annoter « pastille manquante » sur la station PCB-Defect | (3) | faible | une classe de plus |
| Adapter depuis E013 plutôt que E004 | (3), (5) | 1 nuit GPU | moins de cartes saines en alarme sur la nouvelle station |
| RT-DETR en « mode haut rappel » | (4) | mesurer sa vitesse ONNX sur CPU | +25 points sur les défauts minuscules, mais × 3 fausses alarmes |
| Plancher de seuil à 0,05 pour rayure et corps étranger sur cuivre | (5) | une ligne | +17 points de précision, −3 à −4 points de rappel. À décider selon les coûts. |
| Un jeu PCBA réel (SolDef_AI, avec une clé Kaggle) | Partie 2 | quelques jours | sortir du laboratoire VisA |
| Réduire l'oubli pendant l'adaptation (plus de rejeu, ou une distillation) | (3) | 1 à 2 nuits GPU | un seul modèle pour toutes les stations |

---

## Lien avec la suite
Le glossaire (chapitre 16) reprend tous les termes du cours. Le guide du code (chapitre 17) dit, pour chaque fichier, ce qu'il fait et ce qu'il produit.
