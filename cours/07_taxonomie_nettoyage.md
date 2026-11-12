# Chapitre 7 — Une taxonomie unifiée, vérifiée à l'œil, et le nettoyage des labels

> **D'où l'on vient.** L'audit (chapitre 6) a montré quatre sources aux noms de classes différents (`SP`, `spur`, `spur` ; `SC`, `spurious_copper`, `copper`…), avec quelques labels douteux. Pour entraîner **un seul** modèle sur toutes les sources, il faut un vocabulaire commun. Une erreur de correspondance apprendrait au modèle des contradictions.

---

## 7.1 La taxonomie unifiée

### Pour un enfant de 10 ans
Trois écoles notent les mêmes choses avec des mots différents : l'une dit « chat », l'autre « minou », la troisième « félin ». Avant de mélanger leurs cahiers, on se met d'accord sur un seul mot. Mais attention : « lion » n'est pas « chat », même si les deux sont des félins.

### Pour un adulte de 25 ans
Nous avons défini **11 classes unifiées** (`configs/taxonomy.yaml`). L'ordre de la liste fixe les numéros de classe utilisés par YOLO.

| Classe unifiée | DsPCBSD+ | PKU | DeepPCB | PCB-Defect (test) | Description |
|---|---|---|---|---|---|
| `open` | OP | open_circuit | open | open_circuit | piste coupée |
| `short` | SH | short | short | short | pont de cuivre entre deux conducteurs |
| `mouse_bite` | MB | mouse_bite | mousebite | mouse_bite | encoche dans le bord d'une piste |
| `spur` | SP | spur | spur | spur | excroissance sur un bord, qui ne touche rien |
| `spurious_copper` | SC | spurious_copper | copper | spurious_copper | îlot de cuivre isolé |
| `pin_hole` | — | — | pin-hole | — | petit trou dans une zone de cuivre |
| `missing_hole` | — | missing_hole | — | — | pastille sans trou percé |
| `hole_breakout` | HB | — | — | — | trou décentré qui entame l'anneau |
| `scratch` | CS | — | — | — | rayure sur le cuivre |
| `foreign_object_conductor` | CFO | — | — | — | corps étranger sur le cuivre |
| `foreign_object_base` | BMFO | — | — | — | corps étranger sur le substrat |
| *(inconnue à l'entraînement)* | — | — | — | missing_pad | anneau de cuivre incomplet |

Les 5 premières classes sont **partagées** par les 4 sources. Ce sont elles qui servent aux comparaisons entre sources.

### La vérification visuelle
Une correspondance de noms ne suffit pas : il faut **regarder**. Pour chaque classe unifiée, `scripts/p1_02_taxonomy_sheets.py` produit une planche avec une ligne par source (`reports/audit/taxonomy/`). Pour « spur », la sémantique est la même partout (une excroissance sur un bord), même si la taille et l'aspect varient énormément.

![Planche de vérification : spur](figures/fig13_taxonomy_spur.jpg)

*Figure 7.1 — « spur » dans les 4 sources : DsPCBSD+ (cuivre nu, AOI), PKU (vernis vert), DeepPCB (binarisé), PCB-Defect (cuivre brossé).*

Votre exemple « missing hole ≠ hole breakout » est **confirmé**, et il existe même un troisième cas :

![hole_breakout dans DsPCBSD+](figures/fig12a_hole_breakout.jpg)

*Figure 7.2 — `hole_breakout` (DsPCBSD+) : le trou est percé, mais décentré. Il entame l'anneau de cuivre.*

![missing_hole dans PKU](figures/fig12b_missing_hole.jpg)

*Figure 7.3 — `missing_hole` (PKU) : la pastille est là, mais son trou a été effacé (défaut synthétique).*

![missing_pad dans PCB-Defect](figures/fig12c_missing_pad.jpg)

*Figure 7.4 — `missing_pad` (PCB-Defect) : l'anneau de cuivre est incomplet, en forme de C. Aucune source d'entraînement n'a ce défaut.*

Conséquence : `missing_pad` est une **classe jamais vue**. Sur PCB-Defect, on mesure seulement si le défaut est **trouvé**, sous n'importe quelle classe. Ce sera un test de généralisation à un nouveau type de défaut.

### Quand / Pourquoi / Comment
- **Quand ?** Dès qu'on combine plusieurs sources. C'est aussi le cas en Partie 2, avec des catégories d'anomalies différentes.
- **Pourquoi regarder et ne pas se fier aux noms ?** Les noms sont trompeurs. Le dépôt de référence que vous aviez cité garde 6 classes et supprime les 4 classes propres à DsPCBSD+ : près de la moitié des défauts réels (9 885) partent ainsi à la poubelle. Nous les gardons.
- **Comment ?** `Taxonomy.apply()` (`src/pcbdet/data/taxonomy.py`) remplace chaque nom de classe d'origine par son nom unifié. Un nom absent de la table **provoque une erreur** : aucune classe ne peut passer en silence.

---

## 7.2 « Absence de label ≠ absence de défaut »

### Pour un enfant de 10 ans
Si on ne t'a demandé de compter que les oiseaux, tu ne notes pas les écureuils. Ce n'est pas qu'il n'y en a pas, c'est qu'on ne te les a pas demandés.

### Pour un adulte de 25 ans
PKU n'annote ni les rayures ni les corps étrangers. Une rayure non annotée sur une carte PKU n'est donc **pas une erreur** du modèle s'il la détecte. Pour cette raison, chaque source n'est évaluée que sur les classes qu'elle annote (`annotated_classes` dans la taxonomie). En entraînement, le risque inverse existe : une vraie rayure non annotée dans PKU apprend au modèle que « ceci est du fond ». Comme les fonds de PKU sont propres et ses défauts synthétiques, ce risque est faible ici. Il serait plus sérieux avec des sources réelles annotées de façon partielle.

---

## 7.3 Le nettoyage des labels

### Pour un enfant de 10 ans
On corrige les fautes évidentes du corrigé : une réponse écrite deux fois avec deux résultats différents, une case vide. Mais on ne supprime pas une réponse juste sous prétexte qu'elle est longue.

### Pour un adulte de 25 ans
La politique (`src/pcbdet/data/cleaning.py`, JOURNAL D005) est volontairement **prudente**. Un label supprimé à tort est un défaut que le modèle apprendra à ignorer.

| Signal | Nombre | Décision | Raison |
|---|---|---|---|
| boîte dégénérée (< 2 px) | 3 | supprimée | aucune information exploitable |
| conflit de classe (même défaut, 2 classes, IoU > 0,7) | 7 supprimées | on garde la 1re étiquette | deux réponses contradictoires pour un même exemple |
| boîte qui déborde de l'image | 371 | rognée | erreur d'outil d'annotation |
| rayure couvrant toute une zone | 294 | **gardée**, signalée | c'est un vrai défaut de « région », analysé à part |
| boîte très allongée | 60 | **gardée** | les bandes de cuivre parasite sont réellement longues |

Une boîte supprimée n'est jamais effacée du fichier. Elle reçoit un drapeau `dropped:...`, ce qui permet de revenir en arrière.

### Quand / Pourquoi / Comment
- **Quand ?** Après l'audit, avant le découpage en tuiles.
- **Pourquoi si peu de suppressions ?** Les règles automatiques ne voient que les erreurs **géométriques**. Les erreurs de fond, comme les défauts oubliés ou les mauvaises classes, ne se voient qu'en confrontant le modèle aux données, quand ses fausses alarmes les plus sûres s'avèrent être de vrais défauts non annotés (chapitre 10).
- **Comment ?** `cleaning.clean(records)`, appelé dans `scripts/p1_03_prepare_dataset.py`.

---

## Lien avec la suite
Les données sont maintenant unifiées, propres et découpées par carte, sans fuite. Reste le problème central de votre première tentative : **l'échelle**. Comment montrer au modèle des défauts de 9 px (DsPCBSD+) et des photos de 3 000 px (PKU) sans écraser les détails ni perdre le contexte ? C'est le **tuilage** et la **normalisation de la taille apparente**, chapitre 8.
