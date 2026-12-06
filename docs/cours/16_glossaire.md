# Chapitre 16 — Glossaire

Les termes sont classés par ordre alphabétique. Le chapitre où le terme est expliqué en détail est indiqué entre crochets.

**Ablation** — Expérience où l'on change **une seule** chose par rapport à une référence (la *baseline*) pour mesurer son effet. [9]

**Activation (fonction d')** — Fonction non linéaire appliquée à la sortie d'un neurone (ReLU, SiLU). Sans elle, un réseau profond ne serait qu'une grosse somme pondérée. [3]

**Adaptation (à une station)** — Court réentraînement du modèle général avec quelques images annotées d'une nouvelle station d'inspection. 10 images suffisent pour un premier usage, 25 à 50 pour le niveau nominal. [10]

**AOI** (*Automated Optical Inspection*) — Machine d'inspection optique automatique utilisée en usine (caméras, éclairages, algorithmes). DsPCBSD+ provient d'une AOI à caméra linéaire. [1, 6]

**AP** (*Average Precision*) — Aire sous la courbe précision-rappel d'une classe, calculée comme dans COCO (moyenne de la précision sur 101 niveaux de rappel). Ne dépend d'aucun seuil de confiance. [5]

**AP50, AP50-95** — AP avec un seuil d'IoU de 0,5, et moyenne des AP pour les seuils 0,50, 0,55… 0,95. [5]

**Assignateur** (*assigner*) — Partie de l'entraînement d'un détecteur qui décide quelles cases de la grille sont responsables de quel objet. [4]

**Augmentation de données** — Transformation aléatoire des images d'entraînement (retournement, couleur, flou…) pour simuler des variations réelles. [4, 9]

**AUROC** (*Area Under the ROC curve*) — Probabilité qu'un exemple anormal ait un score plus élevé qu'un exemple normal. 0,5 = hasard, 1 = parfait. I-AUROC au niveau de l'image, P-AUROC au niveau du pixel. [12]

**Backbone** (dorsal) — Partie d'un réseau qui extrait des caractéristiques de l'image (le CNN). [4]

**Banque de mémoire** — Dans PatchCore, ensemble de vecteurs de caractéristiques de patchs d'images *normales*. [12]

**Baseline** — Expérience de référence à laquelle on compare toutes les autres (E001). [9]

**Batch** (lot) — Groupe d'images traitées ensemble à chaque pas de descente de gradient (16 tuiles dans nos entraînements). [3]

**Boîte englobante** (*bounding box*) — Rectangle aligné sur les axes qui entoure un objet, noté (x1, y1, x2, y2) ou (centre, largeur, hauteur). [4]

**Carte de caractéristiques** (*feature map*) — Sortie d'une couche de convolution : une image dont chaque pixel indique la présence d'un motif. [3]

**Carte dorée** (*golden image*) — Image de référence d'une carte sans défaut, ici la médiane de plusieurs cartes normales recalées. [13]

**Champ récepteur** — Zone de l'image d'entrée qui influence une case donnée d'une carte de caractéristiques. [3]

**Chevauchement** (*overlap*) — Part commune entre deux tuiles voisines (20 %, soit 128 px pour des tuiles de 640 px), pour qu'un défaut au bord d'une tuile soit entier dans sa voisine. [8]

**Classe agnostique** (évaluation sans classe) — Évaluation qui ne regarde que « un défaut a-t-il été trouvé ici ? », quelle que soit la classe prédite. [5]

**CNN** (*Convolutional Neural Network*) — Réseau de neurones fait de couches de convolution. [3]

**COCO** — Grand jeu de données d'images courantes (80 classes), et protocole d'évaluation de référence. Nos modèles partent de poids pré-entraînés sur COCO. [3, 5]

**Collage** — Assemblage de 4 petites images (DsPCBSD+, mises à l'échelle à 320 px) en une tuile de 640 px, pour ne pas les agrandir artificiellement. [8]

**Confiance** (score) — Nombre entre 0 et 1 associé à une détection, qui exprime la certitude du modèle. [4]

**Convolution** — Opération qui fait glisser un petit noyau de poids sur l'image et calcule une somme pondérée à chaque position. [3]

**Coreset** — Sous-ensemble représentatif d'un grand ensemble de points, choisi ici par k-centres glouton : chaque nouveau point est le plus éloigné des points déjà choisis. [12]

**Cou** (*neck*) — Partie d'un détecteur qui mélange les informations des différents niveaux de grille (P3, P4, P5). [4]

**Descente de gradient** — Méthode d'apprentissage : on modifie chaque poids d'un petit pas dans la direction qui réduit la perte. [3]

**DINOv2** — Modèle de vision de type *transformer*, entraîné sans labels (auto-supervisé), dont les caractéristiques de patchs sont très génériques. [12]

**Écart de domaine** (*domain shift*) — Différence entre les images d'entraînement et celles d'utilisation (caméra, éclairage, procédé, type de carte), qui fait chuter un modèle supervisé. [10]

**ECC** (*Enhanced Correlation Coefficient*) — Méthode de recalage fin qui ajuste une transformation pour maximiser la corrélation entre deux images. [13]

**Effondrement de résolution** — Perte de détails quand une grande image est réduite (par exemple à 640 px) : les petits défauts n'occupent plus que quelques pixels. [2, 8]

**Époque** (*epoch*) — Un passage complet sur toutes les données d'entraînement. [3]

**Faux négatif (FN)** — Défaut réel non détecté. [5]

**Faux positif (FP)** — Détection qui ne correspond à aucun défaut réel (« fausse alarme »). [5]

**Fine-tuning** (affinage) — Poursuite de l'entraînement d'un modèle pré-entraîné sur nos propres données. [3]

**Fuite** (*leakage*) — Présence d'images identiques ou quasi identiques en entraînement et en test, qui gonfle artificiellement les scores. [3, 6]

**Généralisation** — Capacité d'un modèle à bien fonctionner sur des données jamais vues : autres cartes, autres sources. [10]

**Hash perceptuel** (pHash) — Empreinte de 64 bits qui résume les grandes formes d'une image. Deux images presque identiques ont des empreintes proches en distance de Hamming. [6]

**Hough (transformée de)** — Méthode de détection de formes géométriques ; ici, de cercles (les pastilles). [6]

**IoS** (*Intersection over Smaller*) — Aire commune de deux boîtes divisée par l'aire de la plus petite. Vaut 1 quand une boîte est entièrement contenue dans l'autre. Sert à fusionner les doublons entre tuiles. [11]

**IoU** (*Intersection over Union*) — Aire commune de deux boîtes divisée par l'aire totale qu'elles couvrent. [5]

**Leave-one-source-out (LOSO)** — Protocole d'évaluation : on entraîne sur toutes les sources sauf une, et on teste sur celle qu'on a laissée de côté. [10]

**mAP** — Moyenne des AP sur les classes. [5]

**Mosaïque** — Augmentation qui colle 4 images d'entraînement en une seule. [4]

**Négatif** (tuile négative) — Tuile sans aucun défaut, utilisée pour apprendre au modèle ce qui n'est **pas** un défaut. [8]

**NMM** (*Non-Maximum Merging*) — Variante de la NMS qui fusionne les boîtes redondantes en leur union, au lieu de les supprimer. Utile entre tuiles. Seules les boîtes de score comparable (≥ 80 % du meilleur) sont réunies, les autres sont supprimées (chapitre 11 : le bogue). [11]

**NMS** (*Non-Maximum Suppression*) — Suppression des boîtes redondantes : on garde la plus confiante et on retire celles qui la recouvrent trop. [4]

**Normalisation d'échelle** — Mise à l'échelle des images pour que les défauts aient une taille apparente comparable entre sources. [8]

**ONNX** — Format standard d'échange de modèles, exécutable sur CPU par ONNX Runtime, sans PyTorch. [11]

**Optimiseur** — Algorithme qui applique la descente de gradient (SGD, AdamW…). [3]

**Oubli** (*catastrophic forgetting*) — Perte de performance sur les anciennes données quand on réentraîne un modèle sur de nouvelles. Le rejeu le limite. [10]

**P2, P3, P4, P5** — Niveaux de grille d'un détecteur, de pas 4, 8, 16 et 32 pixels. Plus le pas est petit, plus la grille est fine et plus les petits objets sont visibles. [3, 4, 9]

**PatchCore** — Méthode de détection d'anomalies : on mémorise les caractéristiques des patchs d'images normales ; un patch est anormal s'il est loin de tout ce qu'on a mémorisé. [12]

**PCB / PCBA** — Circuit imprimé nu / carte assemblée (avec composants soudés). [1]

**Perte** (*loss*) — Mesure de l'erreur du réseau, que l'entraînement cherche à minimiser. [3]

**Pixel** — Plus petit élément d'une image numérique : un nombre (gris) ou trois (rouge, vert, bleu). [2]

**Poids** — Paramètres appris d'un réseau de neurones. [3]

**Pré-enregistrement** — Écrire le protocole et le critère de succès d'une expérience **avant** d'en voir le résultat, pour ne pas pouvoir l'ajuster après coup. [10]

**Précision** — Part des détections qui sont correctes. [5]

**PRO** (*Per-Region Overlap*) — Métrique de localisation des anomalies : chaque région défectueuse compte autant, petite ou grande. On l'intègre jusqu'à 30 % de faux positifs pixel. [12]

**px/mm** — Résolution d'une photo de carte : nombre de pixels par millimètre réel. [2]

**Rappel** (*recall*) — Part des défauts réels qui sont détectés. C'est la priorité de ce projet. [5]

**Recalage** (*registration*) — Alignement géométrique d'une image sur une autre (translation, rotation, échelle). [13]

**Rejeu** (*replay*) — Pendant une adaptation, mélanger aux nouvelles images autant d'images d'entraînement d'origine, pour limiter l'oubli. [10]

**RT-DETR** — Détecteur à base de *transformer* qui produit directement les objets via des requêtes, sans NMS. [4, 9]

**SAHI** (*Slicing Aided Hyper Inference*) — Technique d'inférence par tuiles : découper, détecter, fusionner. [11]

**Segmentation d'instances** — Prédiction d'un masque de pixels pour chaque objet. [4, 13]

**Seuil de confiance** — Score minimal pour garder une détection. [4, 11]

**Station d'inspection** — Un poste de prise de vue donné : caméra, optique, éclairage, et type de cartes inspectées. Chaque station est un domaine. [10]

**Surapprentissage** (*overfitting*) — Mémorisation des exemples d'entraînement au détriment de la généralisation. [3]

**Taxonomie** — Liste unifiée des classes de défauts et correspondance avec les classes de chaque source. [7]

**Tuile** (*tile*) — Morceau carré (640 × 640 px) d'une image plus grande. [8]

**Validation (ensemble de)** — Données qui servent à choisir les modèles et les réglages, jamais pour la mesure finale. [3]

**Vérité terrain** (*ground truth*) — Les annotations de référence, faites par un humain. [5]

**YOLO** (*You Only Look Once*) — Famille de détecteurs en une étape. Nous utilisons YOLO11 (avec NMS) et YOLO26 (de bout en bout, sans NMS). [4]
