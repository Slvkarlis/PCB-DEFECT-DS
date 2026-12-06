# Chapitre 3 — Les réseaux de neurones convolutifs (CNN)

> **D'où l'on vient.** Une image est un tableau de nombres (chapitre 2). Un défaut y forme un petit motif local : un bord de piste qui s'interrompt, une tache claire là où il devrait y avoir du sombre. Il nous faut une machine qui **apprend toute seule** quels motifs signalent un défaut, à partir d'exemples annotés. C'est le rôle du réseau de neurones convolutif.

---

## 3.1 Le neurone artificiel

### Pour un enfant de 10 ans
Un neurone artificiel, c'est un petit juge. Il regarde quelques nombres, donne plus ou moins d'importance à chacun, fait la somme et dit « oui » si la somme est assez grande. Au début, il donne des importances au hasard. En voyant beaucoup d'exemples corrigés, il ajuste ses importances jusqu'à juger correctement.

### Pour un adulte de 25 ans
Un neurone calcule `y = f(w1·x1 + w2·x2 + … + wn·xn + b)` :
- les `x` sont les entrées (des pixels, ou les sorties d'autres neurones) ;
- les `w` sont les **poids** et `b` le **biais** : ce sont les paramètres appris ;
- `f` est une **fonction d'activation** non linéaire, par exemple `ReLU(z) = max(0, z)` ou `SiLU` dans YOLO. Sans elle, empiler des neurones n'apporterait rien, car une somme de sommes reste une somme.

Un **réseau** empile des milliers de neurones en couches. YOLO11s, notre modèle de base, contient **9,4 millions** de poids.

### Quand / Pourquoi / Comment
- **Quand ?** Dès qu'une règle écrite à la main serait trop compliquée. Personne ne sait écrire la règle « ceci est une morsure de souris sur une piste de 0,1 mm, sous n'importe quel éclairage ».
- **Pourquoi ça marche ?** Avec assez de neurones et des activations non linéaires, un réseau peut approcher des fonctions très complexes.
- **Comment ?** Dans ce projet, on n'écrit jamais les neurones nous-mêmes. On utilise des architectures existantes (YOLO, RT-DETR, WideResNet, DINOv2) fournies par PyTorch, Ultralytics et timm.

---

## 3.2 Apprendre : la fonction de perte et la descente de gradient

### Pour un enfant de 10 ans
Tu es dans le brouillard sur une colline et tu veux descendre dans la vallée. Tu ne vois rien, mais tu sens la pente sous tes pieds. Tu fais un petit pas dans le sens qui descend le plus, puis tu recommences. Après beaucoup de petits pas, tu es en bas. Le réseau fait pareil : la « hauteur », c'est le nombre d'erreurs qu'il fait.

### Pour un adulte de 25 ans
- La **fonction de perte** (*loss*) mesure l'erreur du réseau sur un exemple. Pour un détecteur, elle combine trois termes : position de la boîte (*box loss*), classe (*cls loss*) et précision des bords (*dfl loss*, dans YOLO11). Ce sont les trois colonnes que vous voyez défiler pendant l'entraînement (`box_loss`, `cls_loss`, `dfl_loss`).
- Le **gradient** est la direction de plus forte montée de la perte quand on modifie chaque poids. Il se calcule automatiquement par **rétropropagation**.
- La **descente de gradient** retire au poids une petite fraction du gradient : `w ← w − lr × gradient`. Le **taux d'apprentissage** `lr` est la taille du pas. Nous utilisons `lr0 = 0,01` avec SGD (*descente de gradient stochastique*) et un *momentum* de 0,937 : on garde un peu d'élan d'un pas à l'autre, comme une bille qui roule.
- On ne calcule pas la perte sur toutes les images à la fois, mais par **lots** (*batch*) de 16 tuiles. Une **époque** est un passage complet sur les données d'entraînement. Notre baseline en fait 60.

### Quand / Pourquoi / Comment
- **Quand ?** À chaque entraînement (`scripts/train.py`).
- **Pourquoi fixer l'optimiseur ?** En mode automatique, Ultralytics choisit AdamW ou SGD selon le nombre d'itérations, donc selon la taille du jeu de données. Deux expériences qui ne diffèrent « que » par les données auraient aussi différé par l'optimiseur. Nous l'avons fixé (JOURNAL D009) pour respecter la règle **une seule variable à la fois**.
- **Comment ?** `optimizer: SGD, lr0: 0.01, momentum: 0.937` dans chaque fichier de `configs/experiments/`.

---

## 3.3 La convolution

### Pour un enfant de 10 ans
Prends une petite loupe carrée et promène-la sur toute l'image. À chaque endroit, la loupe répond à une seule question, par exemple « y a-t-il un bord vertical ici ? ». La loupe est la même partout : elle cherche le même motif à tous les endroits. C'est une convolution.

### Pour un adulte de 25 ans
Une **convolution** fait glisser un petit tableau de poids, le **noyau** (par exemple 3 × 3), sur toute l'image. À chaque position, elle calcule la somme des produits entre le noyau et les pixels situés dessous. Le résultat est une nouvelle image, appelée **carte de caractéristiques** (*feature map*), qui s'allume là où le motif du noyau est présent.

Deux propriétés expliquent pourquoi c'est l'outil idéal pour les images :
1. **Partage des poids.** Le même noyau sert partout, donc un défaut est reconnu quelle que soit sa position. Il y a aussi beaucoup moins de poids à apprendre.
2. **Localité.** Chaque sortie ne dépend que d'un petit voisinage, comme un défaut, qui est un motif local.

Dans un CNN, les noyaux ne sont pas écrits à la main : ce sont des poids **appris** par descente de gradient. Les premières couches apprennent d'elles-mêmes des détecteurs de bords et de couleurs, très proches du filtre ci-dessous.

### Exemple tiré de nos données
On applique à une image DsPCBSD+ (lot `E_`, pistes fines) un noyau de Sobel, un détecteur de bords verticaux écrit à la main. La sortie est forte (rouge ou bleu) exactement sur les bords des pistes. Une coupure de piste interrompt ce motif : c'est ce genre d'indice que les couches suivantes combinent.

![Convolution sur une image de PCB](figures/fig02_convolution.png)

*Figure 3.1 — Une convolution 3 × 3 transforme l'image en carte des bords verticaux. Un CNN apprend des dizaines de tels filtres par couche.*

### Quand / Pourquoi / Comment
- **Quand ?** Dans toutes les architectures de ce projet. Même DINOv2, qui est un *transformer*, commence par découper l'image en patchs, ce qui joue un rôle analogue.
- **Pourquoi ?** C'est le moyen le plus économique de chercher le même motif partout.
- **Comment ?** `torch.nn.Conv2d`, empilées par centaines dans YOLO.

---

## 3.4 Empiler les couches : du bord à l'objet, et pourquoi l'image « rétrécit »

### Pour un enfant de 10 ans
La première loupe voit des traits. La loupe suivante regarde les résultats de la première et voit des coins et des courbes. Celle d'après voit des formes : « une piste avec un trou ». À chaque étage, on regarde plus large, mais avec moins de détails.

### Pour un adulte de 25 ans
Un CNN enchaîne des convolutions. Régulièrement, une couche avance de **2 pixels à la fois** (*stride* 2) au lieu de 1. La carte de sortie est alors deux fois plus petite en largeur et en hauteur. Après 3 réductions, une tuile de 640 × 640 devient une grille de 80 × 80 ; on parle de **pas 8**, ou niveau **P3**. Après 4 réductions, on obtient 40 × 40 (pas 16, P4), et après 5, 20 × 20 (pas 32, P5).

Chaque case de ces grilles « résume » une zone de l'image d'autant plus grande que le pas est grand. C'est son **champ récepteur**. On y gagne de la vision d'ensemble, mais on perd de la finesse : **un défaut de 6 pixels occupe moins d'une case de la grille P3**. C'est exactement la raison pour laquelle on ajoutera une tête **P2** (pas 4, grille 160 × 160) au chapitre 9.

### Quand / Pourquoi / Comment
- **Quand y penser ?** Dès qu'on cherche de petits objets.
- **Pourquoi réduire ?** Pour combiner des informations éloignées, par exemple « cette tache est-elle sur une piste ou sur le substrat ? », et pour limiter le coût de calcul.
- **Comment le voir ?** Dans `configs/models/yolo11s-p2.yaml`, chaque ligne `Conv, [.., 3, 2]` est une réduction par 2. Les commentaires `# 1-P2/4`, `# 3-P3/8`, etc. indiquent le pas atteint.

---

## 3.5 Le transfert d'apprentissage (*pré-entraînement*)

### Pour un enfant de 10 ans
Quelqu'un qui sait déjà dessiner des animaux apprendra plus vite à dessiner des voitures que quelqu'un qui n'a jamais tenu un crayon. Il sait déjà tracer des traits et des formes.

### Pour un adulte de 25 ans
Nos modèles partent de poids **pré-entraînés** sur COCO (330 000 photos de la vie courante, 80 classes) ou sur ImageNet. Les premières couches y ont appris des bords, des textures et des formes génériques, qui servent aussi pour un PCB. On **affine** (*fine-tuning*) ensuite tous les poids sur nos tuiles. Avec seulement quelques milliers d'images de défauts, partir de zéro donnerait de bien moins bons résultats.

### Quand / Pourquoi / Comment
- **Quand ?** Presque toujours, sauf avec un énorme jeu de données propre au domaine.
- **Pourquoi ?** Moins de données nécessaires, une convergence plus rapide, une meilleure généralisation.
- **Comment ?** `model: {arch: yolo11s.pt}` charge les poids COCO. Pour une architecture modifiée (`yolo11s-p2.yaml`), `model.load('yolo11s.pt')` transfère tout ce qui a le même nom et la même forme. Le message « Transferred N/M items » le confirme.

---

## 3.6 Le surapprentissage, et pourquoi on sépare entraînement, validation et test

### Pour un enfant de 10 ans
Un élève qui apprend par cœur les réponses des exercices du livre aura 20/20 sur ces exercices, mais ratera l'examen si les questions sont nouvelles. Pour savoir s'il a vraiment compris, il faut l'interroger sur des questions qu'il n'a **jamais vues**.

### Pour un adulte de 25 ans
Un réseau de 9 millions de paramètres peut **mémoriser** ses images d'entraînement au lieu d'apprendre la règle générale : c'est le **surapprentissage**. On sépare donc trois ensembles :
- **entraînement** : pour ajuster les poids ;
- **validation** : pour choisir entre modèles, régler les seuils et arrêter l'entraînement au bon moment ;
- **test** : pour la mesure finale. On n'y touche qu'une fois.

Le piège, très fréquent dans les jeux de PCB, est la **fuite** (*leakage*) : des images quasi identiques présentes à la fois en entraînement et en test. Notre audit l'a mesurée :
- dans PKU, **toutes les images d'une même carte sont la même photo** (14 922 paires à distance de hash 0), avec un défaut collé à un endroit différent ;
- le découpage officiel de DeepPCB mélange les mêmes cartes entre entraînement et test.

Un découpage aléatoire « par image » donnerait des scores flatteurs et faux. Nous découpons **par carte** (chapitre 6).

### Quand / Pourquoi / Comment
- **Quand ?** Avant le premier entraînement, une fois pour toutes (`scripts/p1_03_prepare_dataset.py`).
- **Pourquoi ?** C'est la seule façon de mesurer la **généralisation** à des cartes jamais vues, votre problème (3).
- **Comment ?** Par groupes : une carte, un groupe DeepPCB ou une grappe d'images quasi identiques va entièrement dans un seul ensemble. Ensuite, on vérifie : 0 groupe partagé entre deux ensembles et 0 paire de quasi-doublons entre ensembles (`results/audit/leakage.json`).

---

## Lien avec la suite
Un CNN sait transformer une image en cartes de caractéristiques, avec des grilles de plus en plus grossières (P3, P4, P5). Il reste à lui apprendre à répondre à **notre** question : « où sont les défauts, et de quel type ? ». Répondre par une liste de **boîtes** avec une classe et une confiance, c'est la **détection d'objets**, et YOLO est la famille de détecteurs que nous utilisons : chapitre 4.
