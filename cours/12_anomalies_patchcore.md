# Chapitre 12 — Partie 2 : apprendre seulement le « normal » (détection d'anomalies)

> **D'où l'on vient.** En Partie 1, le détecteur supervisé a appris les défauts à partir de milliers d'**exemples annotés** de chaque type. Sur une ligne de cartes assemblées, cette condition est rarement remplie. Les défauts sont rares, variés (composant brûlé, fondu, manquant, patte tordue…) et parfois **jamais vus** auparavant, comme le `missing_pad` de PCB-Defect en Partie 1. Les cartes **normales**, elles, sont abondantes. D'où l'idée de ne modéliser que la normalité.

---

## 12.1 L'idée de la détection d'anomalies

### Pour un enfant de 10 ans
Tu connais par cœur le visage de ta mère. Le jour où elle porte une fausse moustache, tu le remarques tout de suite, même si personne ne t'a jamais montré de fausse moustache. Tu n'as pas appris « les moustaches » : tu as appris à quoi ressemble ta mère **normalement**, et tu vois ce qui ne colle pas.

### Pour un adulte de 25 ans
On entraîne le système **uniquement sur des images normales**. À l'inspection, il attribue à chaque image, et à chaque pixel, un **score d'anomalie** : à quel point elle s'écarte de tout ce qu'il a vu de normal. Le grand avantage est qu'on n'a besoin d'**aucun exemple de défaut**, et qu'un type de défaut inédit peut être signalé. Il y a deux contreparties :
- le système ne sait pas **nommer** le défaut, seulement signaler « ceci n'est pas normal » ;
- toute variation normale non vue à l'entraînement (un nouveau lot de composants d'une autre couleur) devient une fausse alarme.

### Quand / Pourquoi / Comment
- **Quand ?** Quand les défauts sont rares ou imprévisibles et les cartes normales faciles à collecter. C'est typiquement le cas en début de production d'une nouvelle carte.
- **Pourquoi ?** On ne peut pas annoter ce qu'on n'a jamais vu.
- **Comment ?** Avec **PatchCore** (2022), une référence très solide sur les benchmarks industriels, et une variante récente avec **DINOv2** (de type AnomalyDINO, 2025). Le code est dans `src/pcbdet/anomaly/`.

---

## 12.2 PatchCore : une mémoire de petits morceaux d'images normales

### Pour un enfant de 10 ans
Tu découpes des centaines de photos de cartes normales en petits carrés, et tu ranges tous ces carrés dans une grande boîte. Pour une nouvelle carte, tu prends chacun de ses petits carrés et tu cherches dans la boîte le carré qui lui ressemble le plus. S'il y en a un presque pareil, tout va bien. Si même le plus ressemblant est très différent, ce carré est **bizarre** : c'est peut-être un défaut.

### Pour un adulte de 25 ans
1. **Caractéristiques.** Un CNN pré-entraîné sur ImageNet et **figé**, jamais réentraîné (WideResNet50), transforme chaque image en une grille de vecteurs. On prend les couches intermédiaires 2 et 3 : assez fines pour localiser, assez riches pour décrire. Une moyenne 3 × 3 donne à chaque vecteur un peu de contexte. À 256 × 256 px en entrée, on obtient une grille de 32 × 32 = 1 024 « patchs » par image, chacun décrit par 1 024 nombres.
2. **Banque de mémoire.** On empile les vecteurs de **tous** les patchs de **toutes** les images normales d'entraînement : ~900 images × 1 024 patchs ≈ 925 000 vecteurs.
3. **Coreset.** C'est trop pour chercher vite. On garde un sous-ensemble représentatif de 10 % avec l'algorithme **k-centres glouton** : on prend un patch au hasard, puis à chaque étape celui qui est **le plus loin** de tous ceux déjà retenus. Contrairement à un tirage au hasard, ce choix garde les motifs normaux **rares**. Sur un test contrôlé (5 grands amas et 1 amas rare de 20 points), le coreset couvre tout avec une distance maximale de 4,9, et inclut l'amas rare ; un tirage au hasard de même taille laisse des points à 69,4 et rate l'amas rare.
4. **Score.** Pour une image de test, chaque patch reçoit la **distance à son plus proche voisin** dans la mémoire. La carte de ces distances, agrandie et lissée, est la **carte d'anomalie**. Le score de l'image est son maximum.

### Quand / Pourquoi / Comment
- **Quand ?** Quand les images normales sont bien cadrées et homogènes (une même carte, un même éclairage), comme dans VisA.
- **Pourquoi ça marche ?** Un défaut produit des patchs qui ne ressemblent à **aucun** patch normal. Et puisque rien n'est entraîné, il n'y a pas de surapprentissage possible.
- **Comment ?** `MemoryBankAD(WRN50Features(), (256, 256), coreset_ratio=0.1).fit(images_normales)`, puis `.predict(images_test)` (`scripts/p2_10_anomaly.py`, expérience E100).

**Résultats (test officiel VisA, ≈ 100 normales + 100 anomalies par catégorie) :**

| Catégorie | E100, 256 px : I-AUROC | PRO | E101, 512 px : I-AUROC | PRO |
|---|---|---|---|---|
| pcb1 | 0,962 | 0,926 | **0,990** | **0,970** |
| pcb2 | 0,943 | 0,882 | **0,980** | **0,946** |
| pcb3 | 0,957 | 0,853 | **0,987** | **0,933** |
| pcb4 | 0,992 | 0,894 | **0,998** | **0,910** |
| **moyenne** | 0,964 | 0,889 | **0,989** | **0,939** |

**Doubler la résolution d'entrée (E101) est le réglage qui compte.** À 256 px, un défaut de 20 px de VisA ne fait plus que 3 à 4 px, soit moins d'une case de la grille. À 512 px, il en couvre plusieurs. C'est exactement la leçon de la Partie 1 : **un défaut doit garder assez de pixels dans l'entrée du réseau.**

Coût d'E101 : environ 100 s d'ajustement par catégorie, et 0,07 s par image. Il n'y a aucun entraînement : seulement des cartes normales et un calcul de distances.

---

## 12.3 Une méthode plus récente : DINOv2 + plus proche voisin

### Pour un enfant de 10 ans
C'est la même boîte à petits carrés, mais on décrit chaque carré avec de meilleurs mots. Ces mots viennent d'un modèle qui a appris tout seul, en regardant des millions de photos sans qu'on lui dise ce qu'elles contiennent.

### Pour un adulte de 25 ans
**DINOv2** (Meta, 2023) est un *vision transformer* entraîné de façon **auto-supervisée**, sans labels, sur 142 millions d'images. Ses vecteurs de patchs (un pour chaque carré de 14 × 14 px) sont réputés très génériques. La méthode AnomalyDINO (2025) remplace simplement les caractéristiques WideResNet de PatchCore par celles de DINOv2. On compare avec la **distance cosinus**, et le score de l'image est la moyenne du 1 % de patchs les plus anormaux. Tout le reste est identique, ce qui permet une comparaison propre : une seule variable change, l'extracteur de caractéristiques.

| Catégorie | E102 DINOv2, 448 px : I-AUROC | PRO | E101 PatchCore, 512 px : I-AUROC | PRO |
|---|---|---|---|---|
| pcb1 | 0,973 | 0,944 | 0,990 | 0,970 |
| pcb2 | 0,940 | 0,817 | 0,980 | 0,946 |
| pcb3 | 0,968 | 0,831 | 0,987 | 0,933 |
| pcb4 | 0,979 | 0,899 | 0,998 | 0,910 |
| **moyenne** | 0,965 | 0,873 | **0,989** | **0,939** |

DINOv2 fait jeu égal avec PatchCore à 256 px, mais reste nettement derrière PatchCore à 512 px. Il est aussi plus lent : 0,9 s par image contre 0,07 s. Ses patchs de 14 px restent grossiers pour des défauts de quelques pixels. **Une méthode plus récente n'est pas automatiquement meilleure** : il faut la mesurer sur *votre* problème.

---

## 12.4 Mesurer une détection d'anomalies : I-AUROC, P-AUROC, PRO

### Pour un enfant de 10 ans
On veut savoir deux choses. Est-ce que le système dit « carte bizarre » pour les cartes abîmées et « carte normale » pour les autres ? Et quand il dit « bizarre », est-ce qu'il montre le **bon endroit** ?

### Pour un adulte de 25 ans
- **I-AUROC** (image) : on trie toutes les images par score. L'AUROC est la probabilité qu'une image défectueuse tirée au hasard ait un score plus élevé qu'une image normale tirée au hasard. 0,5 correspond au hasard, 1 à un tri parfait. Cette mesure ne dépend d'aucun seuil.
- **P-AUROC** (pixel) : la même chose, mais sur **tous les pixels** de toutes les images. ⚠ Comme les pixels défectueux sont très rares (0,1 à 3 % de l'image dans VisA), cette mesure reste haute même quand on localise mal les petits défauts.
- **PRO** (*Per-Region Overlap*) : pour un seuil donné, on mesure pour **chaque région défectueuse** la part de ses pixels détectés, puis on fait la moyenne sur les régions. Une petite rayure compte autant qu'une grosse brûlure. On intègre cette courbe tant que les faux positifs pixel ne dépassent pas 30 %. C'est la mesure la plus exigeante pour les petits défauts.

Implémentation et tests : `src/pcbdet/anomaly/metrics.py` et `tests/test_anomaly_metrics.py`. Une carte parfaite donne un PRO supérieur à 0,98, une carte aléatoire inférieur à 0,3.

### Choisir le seuil en pratique
Un AUROC ne dit pas **où couper**. Deux stratégies, toutes deux réglées sur la **moitié A** du test VisA et appliquées à la **moitié B** :
1. **Taux de fausses alarmes maximal** : seuil = quantile 95 % des scores des cartes **normales**. On ne fixe que la part de cartes saines rejetées (5 %), et cela ne demande **aucun défaut**.
2. **Rappel visé** : le seuil le plus haut qui détecte 95 % des cartes défectueuses de la moitié A. Cela demande quelques défauts annotés.

**E101 (PatchCore 512 px), moitié B :**

| Catégorie | Stratégie 1 (5 % de fausses alarmes visées) : anomalies trouvées / cartes saines en alarme | Stratégie 2 (95 % de rappel visé) : anomalies trouvées / cartes saines en alarme |
|---|---|---|
| pcb1 | 96 % / 4 % | 94 % / 2 % |
| pcb2 | 92 % / 6 % | 96 % / 8 % |
| pcb3 | 88 % / 6 % | 84 % / 2 % |
| pcb4 | 100 % / 8 % | 100 % / 6 % |
| **moyenne** | **94 % / 6 %** | **94 % / 5 %** |

Deux observations :
- **La stratégie 1 tient sa promesse sans aucun défaut** : on visait 5 % de fausses alarmes, on obtient 4 à 8 %. C'est ce qui rend PatchCore utilisable **dès le premier jour** sur une nouvelle carte.
- **La stratégie 2 ne garantit pas 95 % de rappel** sur B (84 % sur pcb3). Avec ≈ 50 anomalies par moitié, un seuil réglé sur quelques cas rares est fragile. Un point de pourcentage, c'est une carte.

(Dans la comparaison finale du chapitre 14, les seuils sont réglés sur une partie plus petite de A, pour rester équitable avec le supervisé. Les chiffres y sont donc un peu différents.)

---

## Lien avec la suite
La détection d'anomalies signale l'inhabituel sans rien nommer, et sans avoir besoin de défauts. Les deux autres approches de la Partie 2 font des choix opposés. La **détection supervisée** apprend des défauts annotés, comme en Partie 1. La **comparaison à une référence** compare pixel à pixel avec une carte dorée parfaitement alignée. Chapitre 13.
