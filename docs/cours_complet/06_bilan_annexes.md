# Partie F — Bilan, leçons et suite

## Chapitre 29 — Où en est le projet

| Module | Méthode | État | Ce qui est mesuré |
|---|---|---|---|
| Défauts des cartes nues | YOLO26s E013, tuiles 640 px, ONNX | fait | 85 % des défauts trouvés (bonne boîte), 0,29 fausse alarme par image |
| Mode haut rappel | toutes les détections ≥ 0,01 | fait | rappel maximal 84–100 % ; précision **non mesurée** |
| Identification de carte | ORB + RANSAC | fait | 24 / 24 connues, 24 / 24 inconnues rejetées |
| Composants + BOM | YOLO11m 1 280 px (C04) | fait (indicatif) | mAP50 0,511 ; erreur de comptage ≈ 54 % |
| Anomalies, cartes assemblées | PatchCore 1 % | fait | AUROC 0,963 ; 83 % trouvées ; 7,5 % de fausses alarmes |
| Redressement | transformation de l'identification | fait, avec limite | toutes les photos jugées ; fiable pour pcb3/pcb4, trop de fausses alarmes pour pcb1/pcb2 (trois corrections essayées, aucune installée) |
| Plan Gerber | lecteur RS-274X + superposition ECC | expérimental | cartes synthétiques seulement |
| Lecture des marquages | modèles OCR d'OpenCV | expérimental | puces synthétiques seulement |
| Assistant | règles locales ; Claude en option | fait | Claude désactivé par défaut |
| EfficientAD, C03 | entraînés sur Kaggle | faits, non installés | moins bons que les modèles installés (en validation pour C03) |

### Les limites honnêtes

1. **Aucune vraie photo de la ligne de production** n'a été testée. Tous les chiffres viennent de jeux publics ou
   synthétiques. Un éclairage d'atelier, des reflets ou une autre caméra peuvent tout changer.
2. **Nouvelle station = adaptation** : sans quelques images annotées, le détecteur de défauts trouve 2 % des défauts.
3. **Défauts minuscules** (moins de 16 px) : 50 % trouvés seulement.
4. **Comptage des composants** approximatif : la BOM signale, elle ne tranche pas.
5. **Anomalies : 4 produits seulement** ; redressement peu fiable pour pcb1 et pcb2 ; une photo prise **en biais**
   (perspective) n'est pas corrigée.
6. **Gerber et OCR** : jamais testés sur de vraies données.
7. **Sécurité** : le serveur est prévu pour un poste local, sans mot de passe. Il faudrait ajouter une authentification
   avant de le mettre sur un réseau.
8. **Licences** : certains jeux (PKU, jeux de soudure) n'ont pas de licence explicite ; la licence exacte de RF100 est à
   confirmer avant un usage commercial.

## Chapitre 30 — Les leçons du projet

Ces leçons valent pour n'importe quel projet d'intelligence artificielle.

1. **La taille apparente décide de tout.** Partie 1 (tuiles), partie 2 (512 px contre 256 px), composants (1 280 px
   contre 640 px), redressement (cadrage) : à chaque fois, le modèle ne marche bien que dans les conditions où il a appris.
2. **Regarder les données avant d'entraîner.** L'audit a révélé que PKU était une seule photo par carte, et l'audit de la
   plateforme a révélé du code jamais enregistré dans git.
3. **Une hypothèse n'est pas un résultat.** « Plus de diversité suffit à généraliser » semblait évident ; c'était faux.
4. **Changer une seule chose à la fois**, et connaître le bruit du hasard (les graines) avant de crier victoire.
5. **Regarder les exemples, pas seulement les chiffres.** Le bogue de fusion a été trouvé en regardant les boîtes, et
   les deux sens de pcb1 en regardant les photos.
6. **Ne jamais régler sur le test.** Moitié A pour régler, moitié B pour mesurer. Même quand la tentation est forte.
7. **Un seuil ne corrige pas un score qui ne sépare pas.** Il faut d'abord regarder l'AUROC.
8. **Dire ce qu'on ne sait pas.** « Non mesuré », « expérimental », « à vérifier » : un outil honnête est plus utile
   qu'un outil qui promet trop.
9. **Prévoir la petite machine.** Pas de GPU : entraînement déporté sur Colab, utilisation en ONNX, scripts longs reprenables.

## Chapitre 31 — La suite du travail

| Priorité | Travail | Besoin |
|---|---|---|
| 1 | Tester sur de **vraies photos** : cartes nues, cartes assemblées avec leur BOM, puces en gros plan, une carte avec son Gerber | des photos de la ligne |
| 2 | Corriger le redressement de pcb1 et pcb2 : banques réapprises sur photos redressées (tolérance par produit et orientations apprises déjà essayées, chapitre 28) | GPU Colab |
| 3 | Composants : découper les photos en **tuiles** pour les petits CMS (comme la partie 1) | GPU (Colab ou Kaggle) |
| 4 | EfficientAD plus long (70 000 pas comme l'article) | GPU (Kaggle) |
| 5 | Ajouter un nouveau produit au module d'anomalies (100 à 900 photos normales de la station) | photos + Colab |
| 6 | Mesurer la précision du mode haut rappel | prédictions de validation |
| 7 | Authentification et multi-postes, si la plateforme sort du PC | — |

## Chapitre 32 — Vérifier par vous-même

### Lancer la plateforme

```
./.venv/Scripts/python.exe -I app/server.py
```

Puis ouvrir `http://127.0.0.1:8000` dans le navigateur, onglet **Inspection**, et déposer un fichier de `samples/`.
Comparer le résultat avec `samples/LISEZMOI.md`.

### Lancer les tests

```
./.venv/Scripts/python.exe -I -m pytest -q tests
```

Résultat attendu : 29 tests réussis.

### Refaire tout le projet

Le guide de TP `docs/guide/GUIDE_TP_PCB_Intelligence.pdf` reprend chaque étape, commande par commande, avec les
résultats attendus. Ce cours explique le **pourquoi** ; le guide explique le **comment**.

### Retrouver un chiffre

Chaque chiffre de ce cours se retrouve dans `docs/PLATEFORME.md` (plateforme), `reports/rapport_partie1.md` et
`reports/rapport_partie2.md` (parties 1 et 2), avec le nom du script qui l'a produit et du fichier de résultats.

# Annexes

## Annexe 1 — Glossaire en mots simples

| Mot | Explication simple |
|---|---|
| **Ablation** | Expérience où l'on change une seule chose pour voir son effet. |
| **Annotation (label)** | La bonne réponse écrite par un humain sur une image (« ici, un court-circuit »). |
| **Anomalie (détection d')** | Apprendre seulement le normal, et signaler ce qui s'en écarte. |
| **AOI** | Inspection optique automatique : caméra + programme qui contrôle les cartes en usine. |
| **AUROC** | Chance qu'une carte anormale ait un score plus haut qu'une carte normale. 1 = parfait, 0,5 = hasard. |
| **Banque mémoire** | Dans PatchCore, la collection de « morceaux de cartes normales ». |
| **BOM** | Liste des composants prévus sur la carte (*Bill Of Materials*). |
| **Boîte** | Rectangle qui entoure un objet détecté. |
| **Carte de chaleur** | Image colorée qui montre où le score d'anomalie est élevé. |
| **Colab** | Service de Google qui prête un ordinateur avec GPU dans le navigateur. |
| **Convolution** | Petite fenêtre qui glisse sur l'image et réagit à un motif (bord, coin…). |
| **Coreset** | Échantillon réduit mais bien réparti de la banque mémoire (1 % ou 10 %). |
| **CPU / GPU** | Processeur principal / carte graphique (très rapide pour l'IA). |
| **Écart de domaine** | Différence entre les images d'apprentissage et les images réelles (caméra, éclairage…), qui fait échouer un modèle. |
| **Entraînement / validation / test** | Les trois tas d'images : apprendre, choisir, mesurer. |
| **Époque** | Un passage complet sur toutes les images d'entraînement. |
| **Fausse alarme (faux positif)** | Le modèle signale un défaut qui n'existe pas. |
| **Défaut manqué (faux négatif)** | Un vrai défaut que le modèle n'a pas trouvé. |
| **Fuite de données** | Une image du test a été vue à l'entraînement : la mesure est faussée. |
| **Gerber** | Fichier du plan de fabrication du cuivre d'une carte. |
| **Graine** | Le point de départ du hasard d'un entraînement ; changer de graine mesure la part de chance. |
| **Inférence** | Utiliser un modèle déjà entraîné sur une nouvelle image. |
| **IoU** | Recouvrement entre deux boîtes (0 = aucun, 1 = identiques). |
| **mAP50** | Note de 0 à 1 qui résume rappel et précision d'un détecteur. |
| **Moitié A / moitié B** | Le test de VisA coupé en deux : A pour régler, B pour mesurer. |
| **NMS** | Étape qui supprime les boîtes en double. |
| **OCR** | Lecture automatique de texte sur une image. |
| **ONNX** | Format standard pour enregistrer un modèle et l'utiliser sans les outils d'entraînement. |
| **ORB** | Méthode qui repère des points remarquables sur une image. |
| **Parité** | Vérifier que deux versions d'un code ou d'un modèle donnent exactement les mêmes résultats. |
| **Patch** | Petit carré d'image. |
| **PatchCore** | Méthode d'anomalie : compare chaque patch à une banque de patchs normaux. |
| **PCB / PCBA** | Carte nue / carte assemblée. |
| **Précision** | Part des alarmes qui sont justes. |
| **Rappel** | Part des vrais défauts qui sont trouvés. |
| **RANSAC** | Méthode qui garde seulement les correspondances cohérentes entre elles. |
| **Redressement** | Remettre droite une photo tournée ou zoomée, dans le cadre de la photo de référence. |
| **Réseau de neurones** | Programme à millions de réglages qui apprend à partir d'exemples. |
| **Routage** | Envoyer la photo vers les bons modules (carte nue ou assemblée). |
| **Score de confiance** | Nombre entre 0 et 1 : à quel point le modèle est sûr. |
| **Seuil** | Valeur au-dessus de laquelle on déclenche une alarme. |
| **Supervisé** | Apprentissage avec des exemples annotés de ce qu'on cherche. |
| **Taille apparente** | Taille d'un objet en pixels sur l'image (pas en millimètres). |
| **Taxonomie** | Liste commune des types de défauts. |
| **Tuile** | Carré de 640 px découpé dans une grande photo. |
| **YOLO** | Famille de détecteurs d'objets rapides. |

## Annexe 2 — La chronologie détaillée

| Date | Étape | Trace dans le dépôt |
|---|---|---|
| 8 nov. | Environnement, recherche et téléchargement des jeux, audit, taxonomie, découpage, tuiles ; première tentative refaite (E000) | `JOURNAL.md` D001–D010, O001–O003 |
| 8 nov. (soir) | Données des cartes assemblées (VisA), protocole moitiés A/B | O004, O005, D011 |
| 9 nov. | Étude de résolution ; PatchCore 256 px ; comparaison à une référence | E000b, E100, E120 |
| 10–11 nov. | Ablations (E001–E011), tests de généralisation, partie 2 (E101, E110, fusion) ; bogue de fusion trouvé et corrigé | P005, D016 |
| 12 nov. | Adaptation à une nouvelle station, modèle final E013, rapports, cours | commit `eb0fc69` |
| 27 nov. après-midi | Plateforme : serveur, interface, historique, PDF, CSV, identification, BOM, assistant ; restauration du code de données | `6b00494`, `f2bc946` |
| 27 nov. soir | Claude vision optionnel ; détecteur de composants C02 | `76111a0`, `a19f718` |
| 27 nov. nuit | Anomalies PatchCore, haut rappel, Gerber, OCR, guide de TP, échantillons | `947b797` → `9d82dd1` |
| 28 nov. midi | Redressement des photos tournées (D-P25) | `8733d52` |
| 28 nov. soir | Vrai test sur 396 photos jamais vues (moitié B) | `ec97a71` |
| 28 nov. nuit | Essai de seuils pour photos redressées (moitié A), non installé | `750c46b` |
| 29 nov. | Ce cours ; chapitre 8 corrigé | `74a098b`, `d0256f4` |
| 1er déc. | pcb1 photographié dans deux sens ; tolérance par produit et orientations apprises essayées, non installées ; pas de GPU Colab disponible | `5b7aeeb` |
| 2 déc. | Entraînements sur Kaggle : C04 (YOLO11m) installé ; C03 et EfficientAD mesurés, non installés | `084b6a3` |

## Annexe 3 — Réponses aux questions

### Chapitre 5

1. Rappel = 45 ÷ 50 = **90 %**. Précision = 45 ÷ (45 + 5) = **90 %**.
2. Parce que le modèle a pu apprendre ces images par cœur : le score serait beaucoup trop optimiste et ne dirait rien
   de son comportement sur de nouvelles cartes.
3. Il ne sert à rien : il trie les cartes comme le ferait le hasard (pile ou face).
4. Parce que, quand on réduit la photo, le défaut passe de quelques dizaines de pixels à quelques pixels : sa taille
   apparente devient trop petite pour que le modèle le reconnaisse.
   Attention : au chapitre 8, on verra que pour la première tentative ce n'était pas la cause principale.

### Chapitre 12

1. La première tentative a appris sur des photos entières réduites à 640 px, donc sur des défauts petits. Un recadrage de
   640 px n'est pas réduit : ses défauts paraissent environ 5 fois plus gros que ce qu'elle a appris, et elle ne les
   reconnaît plus. La photo entière, réduite comme à l'entraînement, retrouve la bonne échelle. Un détecteur ne marche
   qu'à l'échelle apparente où il a appris.
2. Mettre **toutes les cartes saines** dans l'entraînement (E008, puis E013).
3. C'est la différence entre les images d'apprentissage et celles d'une nouvelle station (caméra, éclairage, procédé).
   Le projet la corrige par **adaptation** : un court réentraînement avec 10 à 50 images annotées de la nouvelle station.
4. Un score bas ne dit pas pourquoi il est bas : il faut regarder les exemples (ici, les boîtes prédites) avant de conclure.

### Chapitre 15

1. Parce qu'il apprend seulement à quoi ressemble une carte normale ; tout ce qui s'en écarte est signalé, même un
   défaut jamais vu.
2. Tous les morceaux de pcb3 seraient loin de la banque de pcb1 : le score serait énorme et la carte toujours
   « anormale ». C'est pour ça qu'on reconnaît le produit d'abord.
3. Pour régler (seuils, combinaison) sur une moitié et mesurer honnêtement sur l'autre, jamais utilisée pour régler.
4. Parce que deux vraies photos d'une carte normale ne sont jamais identiques au pixel près : reflets, couleur, position
   fine des composants changent, et la différence brute les prend pour des défauts.

### Chapitre 24

1. Parce qu'un modèle ne sait juger que le type d'image qu'il a appris : E013 n'a vu que des cartes nues.
2. Parce qu'aucune donnée n'existe pour apprendre la gravité ; une règle écrite est lisible, vérifiable et modifiable.
3. La transformation géométrique (rotation, zoom, décalage) entre la photo et la référence ; elle sert au redressement.
4. Parce que le comptage des composants est approximatif (≈ 56 % d'erreur) : un écart peut venir du modèle et non de la carte.
5. Parce que sa banque ne contient que des morceaux du produit appris : sur un autre produit, son score n'aurait aucun sens.
   Mieux vaut « non évalué » qu'un faux verdict.

### Chapitre 28

1. Parce que PatchCore compare des morceaux d'image appris dans un cadrage précis ; tournés, ces morceaux ne ressemblent
   plus à ceux de la banque et le score monte.
2. De l'identification (ORB + RANSAC), qui calcule comment la photo est placée par rapport à la photo de référence.
3. Parce que les cartes normales de ce test étaient la photo de référence elle-même, une image d'entraînement : on ne
   pouvait pas en déduire le taux de fausses alarmes sur des photos jamais vues.
4. Parce que choisir une règle en regardant les résultats de la moitié B, c'est régler sur le test : le chiffre obtenu
   serait trop optimiste et ne voudrait plus rien dire.
5. Pour pcb1 et pcb2, les scores des photos redressées normales et anormales se mélangent (AUROC 0,69–0,79). Quel que
   soit le seuil, on laisse passer des anomalies ou on arrête des cartes normales : c'est le score qu'il faut améliorer,
   pas le seuil.
6. Parce que la lumière et les ombres de la photo retournée viennent de l'autre côté : aucune photo d'apprentissage ne
   ressemblait à ça. PatchCore compare des morceaux d'image ; ces morceaux-là ne ressemblent à rien dans sa banque, donc
   le score monte. La banque connaissait déjà les deux sens : il ne fallait pas retourner la photo.
