# Chapitre 2 — Ce qu'est une image pour un ordinateur

> **D'où l'on vient.** Au chapitre 1, nous avons posé le problème : trouver automatiquement des défauts minuscules sur des photos de circuits imprimés. Avant de parler d'intelligence artificielle, il faut comprendre ce que la machine reçoit réellement quand on lui « montre » une photo. Tout le reste du cours (réseaux de neurones, tuiles, échelle) repose sur ce chapitre.

---

## 2.1 Le pixel

### Pour un enfant de 10 ans
Imagine une mosaïque faite de milliers de petits carreaux de couleur. De loin, tu vois une image. De près, tu ne vois que des carreaux. Chaque carreau, c'est un **pixel**. L'ordinateur, lui, ne voit jamais l'image « de loin » : il ne connaît que la liste des carreaux et la couleur de chacun, écrite avec des nombres.

### Pour un adulte de 25 ans
Une image numérique est un **tableau de nombres**, de hauteur H et de largeur W. En niveaux de gris, chaque case contient un entier de 0 (noir) à 255 (blanc). En couleur, chaque case contient **trois** nombres : rouge, vert, bleu (R, V, B). L'image est alors un tableau de taille H × W × 3 : c'est ce qu'on appelle un *tenseur* à trois dimensions. OpenCV, la bibliothèque que nous utilisons pour lire les images, range les canaux dans l'ordre B, V, R. C'est une source classique de bugs, et c'est pourquoi le code contient souvent `img[:, :, ::-1]`, qui remet les canaux dans l'ordre R, V, B.

Une image DsPCBSD+ de 226 × 226 pixels en couleur, c'est donc 226 × 226 × 3 = **153 228 nombres**. Une photo PKU de 3 034 × 1 586 pixels, c'est 14,4 millions de nombres.

### Quand / Pourquoi / Comment
- **Quand ?** Toujours. Tout traitement commence par la lecture du fichier en tableau (`cv2.imread` dans tous nos scripts).
- **Pourquoi c'est important ?** Un détecteur ne « comprend » pas une piste de cuivre. Il calcule sur ces nombres. Si un défaut ne couvre que 2 pixels, il ne représente que 6 nombres parmi des millions : c'est trop peu pour être reconnu.
- **Comment ?** `img = cv2.imread(chemin)` renvoie un tableau NumPy `uint8` de forme (H, W, 3).

### Exemple tiré de nos données
La figure ci-dessous montre une vraie image de DsPCBSD+ contenant un défaut « spur », une petite excroissance de cuivre. On agrandit une zone de 8 × 8 pixels et on affiche la valeur de gris de chaque pixel. Les valeurs proches de 200 correspondent au cuivre clair, celles proches de 40 au substrat sombre. Le défaut n'est qu'un petit groupe de valeurs « claires » là où on attendrait des valeurs « sombres ».

![Une image est un tableau de nombres](figures/fig01_image_pixels.png)

*Figure 2.1 — Ce que voit l'ordinateur : un nombre par pixel et par canal. Le défaut est une petite anomalie dans ce tableau.*

---

## 2.2 La résolution, et pourquoi la taille des défauts en pixels compte plus que tout

### Pour un enfant de 10 ans
Si tu prends une photo d'une fourmi de très loin, la fourmi n'occupe qu'un ou deux carreaux de la mosaïque : impossible de savoir que c'est une fourmi. Si tu t'approches, elle occupe des centaines de carreaux et tu vois ses pattes. Pour reconnaître un défaut, il faut qu'il occupe **assez de carreaux**.

### Pour un adulte de 25 ans
La **résolution** d'une photo de carte se mesure en **pixels par millimètre (px/mm)** : combien de pixels représentent un millimètre réel. Elle dépend de la caméra, de l'objectif et de la distance. La taille d'un défaut en pixels vaut alors sa taille réelle multipliée par la résolution. Dans notre audit, nous avons mesuré :

| Source | Résolution | Comment on l'a mesurée |
|---|---|---|
| PKU | 22,4 à 40,6 px/mm selon la carte | écart entre pastilles de composants traversants (pas standard de 2,54 mm) |
| DeepPCB | 48 px/mm | indiqué par les auteurs |
| PCB-Defect | ≈ 58–63 px/mm | scanner à 1 600 dpi, confirmé par la largeur des pistes |
| DsPCBSD+ | ≈ 60 px/mm (hypothèse) | non publiée ; estimée d'après la taille des trous |

Le point essentiel, découvert pendant l'audit, est que **la même résolution ne donne pas la même taille de défaut** : les défauts réels de DsPCBSD+ font ≈ 0,2–0,4 mm, ceux, synthétiques, de PKU ≈ 2–3 mm. On y reviendra au chapitre 8, car c'est ce qui a changé notre façon de « normaliser l'échelle ».

### Quand / Pourquoi / Comment
- **Quand s'en soucier ?** Chaque fois qu'une image change de taille : quand un modèle la réduit automatiquement, quand on recadre, quand on photographie une autre carte.
- **Pourquoi ?** Un réseau de neurones a une taille minimale d'objet qu'il sait voir. Avec la tête habituelle de YOLO, un objet de moins de ~8 pixels est très difficile à trouver (chapitre 4).
- **Comment la mesurer ?** Sur un PCB, on peut utiliser des repères standard : le pas de 2,54 mm des empreintes de composants (méthode de `src/pcbdet/data/scale.py`, fonction `pitch_px_per_mm`) ou la largeur typique des pistes (`trace_width_px`).

### Exemple tiré de nos données : le même défaut à trois résolutions
Voici le plus petit défaut annoté des cartes PKU de test, une coupure de piste. Dans la photo originale, sa boîte fait 30 × 34 pixels. Lors de votre première tentative, YOLO réduisait toute la photo (2 868 px de large) à 640 px, soit un facteur 0,22 : le défaut ne fait plus que **6 × 7 pixels**, et la piste coupée à peine 2 pixels de large. Dans nos tuiles (photo réduite seulement de moitié), il fait 15 × 17 pixels.

![Le même défaut à trois résolutions](figures/fig03_resolution_collapse.png)

*Figure 2.2 — « Effondrement de résolution » : à gauche, ce que voyait le modèle de la première tentative ; au centre, ce que voit notre pipeline. Le défaut passe de 6 × 7 px à 15 × 17 px.*

---

## Lien avec la suite
Nous savons maintenant qu'une image est un grand tableau de nombres, et qu'un défaut n'en est qu'une toute petite partie, d'autant plus petite que la résolution est faible. Il faut maintenant une machine capable de repérer, dans ce tableau, des **motifs** locaux (un bord de piste interrompu, une excroissance), quelle que soit leur position. C'est exactement ce que fait un **réseau de neurones convolutif** : chapitre 3.
