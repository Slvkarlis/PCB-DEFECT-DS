# Chapitre 6 — Les données : l'audit qui a tout recadré

> **D'où l'on vient.** Nous savons ce qu'est une image, comment un CNN et YOLO détectent des objets, et comment mesurer le résultat (chapitres 2 à 5). Avant d'entraîner quoi que ce soit, il fallait connaître la matière première. Un modèle n'est jamais meilleur que ses données, et vos problèmes (2) et (3) accusaient justement les données. L'audit (`scripts/p1_01_audit.py`, résultats dans `reports/audit/`) a été l'étape la plus instructive du projet.

---

## 6.1 Les quatre sources de PCB nus

### Pour un enfant de 10 ans
Pour apprendre à reconnaître les champignons vénéneux, il vaut mieux des photos venant de plusieurs forêts, prises par plusieurs personnes, que mille photos du même champignon. Nous avons rassemblé des photos de circuits venant de quatre « forêts » différentes.

### Pour un adulte de 25 ans
| Source | Ce que c'est | Images | Défauts | Rôle |
|---|---|---|---|---|
| **DsPCBSD+** (2024) | vrais défauts d'usine, machine AOI à caméra linéaire, recadrages de 226 px, cuivre nu | 10 259 | 20 276, 9 classes | entraînement principal |
| **PKU-Market-PCB** (2019) | photos de 10 cartes finies (vernis vert), défauts **synthétiques** | 693 + 10 références | 2 953, 6 classes | entraînement complémentaire |
| **DeepPCB** (2019) | paires modèle/test **binarisées** (noir et blanc), 48 px/mm | 1 500 paires | 10 013, 6 classes | entraînement + paires de référence |
| **PCB-Defect** (2025) | 230 scans de cartes artisanales simple face | 230 | 1 704, 6 classes | **test final uniquement** |

Chacune a été téléchargée depuis sa source officielle. Pour DsPCBSD+ et PCB-Defect, la somme de contrôle a été vérifiée. La licence a aussi été vérifiée : CC BY 4.0 pour DsPCBSD+, PCB-Defect et VisA, MIT pour DeepPCB. PKU n'a pas de licence explicite et n'est donc utilisable que pour la recherche.

### Quand / Pourquoi / Comment
- **Quand ?** Toujours **avant** le premier entraînement.
- **Pourquoi ?** Pour savoir ce que le modèle pourra ou ne pourra pas apprendre, et pour éviter de mesurer des illusions.
- **Comment ?** Chaque source est convertie dans un **format commun** (`ImageRecord`, défini dans `src/pcbdet/data/records.py`) par un lecteur dédié (`src/pcbdet/data/sources/*.py`). Tout le reste du code, de l'audit à l'entraînement, fonctionne ensuite sur ce format, quelle que soit la source. C'est ce qui a permis à la Partie 2 de réutiliser le code de la Partie 1.

---

## 6.2 Combien de cartes différentes ? Le vrai nombre derrière les « images »

### Pour un enfant de 10 ans
Mille photos de ta chambre prises sous mille angles, cela reste ta chambre. Si tu veux apprendre à reconnaître « une chambre », il te faut des photos de beaucoup de chambres différentes.

### Pour un adulte de 25 ans
Le nombre d'images est trompeur ; ce qui compte pour la généralisation, c'est le nombre de **cartes** (ou de dessins de circuit) différentes :
- **PKU : 10 cartes seulement.** Les « 1 386 images » sont 693 images, plus leurs **copies tournées**, que nous avons écartées.
- **PCB-Defect : 22 dessins**, et non « 230 cartes uniques ». Le nom de fichier d'origine (`61-1-4.png`) commence par l'identifiant du dessin.
- **DeepPCB : 11 groupes** de cartes.
- **DsPCBSD+ : inconnu.** Aucun identifiant de carte n'est fourni, mais les images viennent toutes d'**une seule usine**.

C'est la confirmation chiffrée de votre problème (3). Avec 10 cartes, un modèle peut « apprendre les cartes » au lieu d'apprendre les défauts.

### La découverte la plus importante sur PKU
En soustrayant une image défectueuse de la photo de référence de sa carte, on obtient… presque rien. Hors des boîtes, l'écart moyen est de 2 niveaux de gris, soit le bruit de compression JPEG, et **aucun** pixel ne diffère de plus de 30. Autrement dit, chaque image « défectueuse » de PKU est **la même photo** que la carte saine, sur laquelle on a **collé numériquement** quelques défauts.

![PKU : la même photo, avec des défauts collés](figures/fig11_pku_same_photo.png)

*Figure 6.1 — À gauche, la photo de référence de la carte 06 ; au centre, une image « défectueuse » ; à droite, leur différence. Seuls les défauts collés (cadres cyan) apparaissent.*

Conséquences :
1. C'est la preuve de votre problème (2) : défauts synthétiques, fonds identiques.
2. Les scores de ~99 % publiés sur PKU sont **gonflés** : un découpage aléatoire met en test des photos déjà vues en entraînement, à un défaut près.
3. À l'inverse, c'est le cas idéal pour la **comparaison à une référence** : une simple soustraction retrouve 98,4 % des défauts PKU (chapitre 13).

---

## 6.3 La taille des défauts et l'échelle

### Pour un enfant de 10 ans
Une fourmi et un éléphant ne se reconnaissent pas avec la même loupe. Il faut savoir à quelle taille apparaissent les défauts dans chaque source pour savoir comment les montrer au modèle.

### Pour un adulte de 25 ans
Pour chaque défaut, on mesure sa **taille en pixels**, √(largeur × hauteur), et sa **taille physique** en mm, grâce à la résolution estimée de chaque source. Pour PKU, cette résolution vient du **pas de 2,54 mm** entre pastilles de composants traversants, détectées automatiquement par une transformée de Hough (figure 6.2).

![Mesure de l'échelle des cartes PKU par le pas des pastilles](figures/fig09_pku_pitch_scale.jpg)

*Figure 6.2 — Les cercles rouges sont les pastilles détectées. L'écart le plus fréquent entre voisines vaut 2,54 mm. La barre jaune mesure 10 mm. Les 10 cartes PKU ont été photographiées à trois distances différentes : 22,4, 27,2 et ≈ 40 px/mm.*

![Taille des défauts par source](figures/fig08_defect_sizes.png)

*Figure 6.3 — Gauche : taille des défauts en pixels, à la résolution d'origine. Droite : taille physique en mm. Les défauts réels de DsPCBSD+ font ≈ 0,2–0,4 mm ; les défauts synthétiques de PKU ≈ 2–3 mm.*

Ce que montre la figure 6.3 :
- En **pixels**, DsPCBSD+ a des défauts de ~10–20 px (5 % font moins de 9 px), DeepPCB ~34 px, PKU ~66 px et PCB-Defect ~85 px.
- En **millimètres**, les sources diffèrent d'un **facteur 10**. Les défauts d'une carte industrielle fine sont bien plus petits que ceux d'une carte artisanale à pistes de 0,5 à 2 mm.

⚠ **Contradiction avec une hypothèse de départ.** Le plan prévoyait de « normaliser l'échelle entre sources », c'est-à-dire de ramener tout le monde au même nombre de px/mm. Cette figure montre que ce serait une erreur : aucun px/mm commun ne convient, puisque les défauts de DsPCBSD+ deviendraient minuscules ou ceux de PKU énormes. Nous normalisons plutôt la **taille apparente des défauts** (chapitre 8).

---

## 6.4 La qualité des labels

### Pour un enfant de 10 ans
Si le corrigé du professeur contient des erreurs, l'élève apprend des erreurs. Avant de faire travailler le modèle, on relit le corrigé.

### Pour un adulte de 25 ans
Des contrôles automatiques (`src/pcbdet/data/audit.py`, fonction `label_checks`) ont signalé dans DsPCBSD+ :
- **329 boîtes « énormes »** (plus de 50 % de l'image), dont 294 rayures (CS) qui encadrent toute une zone rayée. Ce sont des annotations de **région**, peu cohérentes d'une image à l'autre : tantôt toute l'image, tantôt une rayure précise ;
- **14 conflits** : le même défaut étiqueté deux fois, avec deux classes différentes ;
- **3 boîtes dégénérées**, de moins de 2 px de côté.

Dans PKU, les boîtes sont **lâches** : beaucoup plus grandes que les pixels réellement modifiés. La comparaison à la référence le démontre, avec un rappel de 98 % à IoU 0,1 mais de 7,5 % à IoU 0,5. Le nettoyage est décrit au chapitre 7. Les erreurs invisibles aux règles automatiques, comme les défauts **non annotés**, sont recherchées après l'entraînement, en examinant les « fausses alarmes » les plus confiantes du modèle (chapitre 10).

![Nombre de défauts par classe et par source](figures/fig10_class_counts.png)

*Figure 6.4 — Le déséquilibre des classes : rapport de 5 entre la classe la plus et la moins fréquente dans DsPCBSD+ (spur 4 584 contre short 915), presque aucun dans PKU.*

---

## 6.5 Les fuites : des images quasi identiques en entraînement et en test

### Pour un enfant de 10 ans
Si l'examen contient exactement les exercices faits en classe, une bonne note ne prouve rien. Il faut vérifier qu'aucune question de l'examen n'est un exercice déjà vu.

### Pour un adulte de 25 ans
Pour repérer les quasi-doublons, on calcule pour chaque image un **hash perceptuel** (pHash). C'est une empreinte de 64 bits qui résume ses grandes formes. Deux images presque identiques ont des empreintes qui ne diffèrent que de quelques bits ; c'est la **distance de Hamming** (`src/pcbdet/data/leakage.py`). Les résultats :
- **PKU :** 14 922 paires à distance 0. Toutes les images d'une carte se ressemblent au bit près.
- **DsPCBSD+ :** 250 paires à distance 0, dont 73 à cheval sur son découpage officiel.
- **DeepPCB :** son découpage officiel met des images des **mêmes groupes de cartes** en entraînement et en test, pour 7 groupes sur 11.

Nous avons donc refait tous les découpages **par groupe** : une carte PKU, un groupe DeepPCB ou une grappe de quasi-doublons DsPCBSD+ va entièrement dans un seul ensemble. Contrôle final : **0 groupe à cheval** et **0 paire de quasi-doublons entre ensembles** (`reports/audit/leakage.json`).

### Quand / Pourquoi / Comment
- **Quand ?** Avant de découper, puis de nouveau après, pour vérifier.
- **Pourquoi ?** Sans cela, on mesure la mémoire du modèle, pas sa généralisation. On ne peut alors rien dire de votre problème (3).
- **Comment ?** `scripts/p1_03_prepare_dataset.py` : PKU est découpé par carte (test : 06 et 11), DeepPCB par groupe, DsPCBSD+ par grappe de hash, et PCB-Defect reste tout en test.

---

## Lien avec la suite
L'audit a montré que les sources n'appellent pas les mêmes choses par les mêmes noms. Le « missing hole » de PKU, le « hole breakout » de DsPCBSD+ et le « missing pad » de PCB-Defect sont-ils le même défaut ? Avant d'entraîner un seul modèle sur les quatre sources, il faut une **taxonomie unifiée**, vérifiée à l'œil : chapitre 7.
