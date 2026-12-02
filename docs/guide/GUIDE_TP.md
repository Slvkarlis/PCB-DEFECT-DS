%title TP — PCB Intelligence
%subtitle Refaire tout le projet soi-même : de l'environnement à la plateforme d'inspection
%meta Guide pas à pas · version du 27 novembre 2026 · branche « platform »

# Avant de commencer

## Présentation du TP

Ce document est un **énoncé de TP complet**. Si vous suivez toutes les étapes dans l'ordre, vous refaites vous-même
l'ensemble du travail : préparation de l'environnement, données, entraînement des modèles sur Google Colab,
intégration dans une plateforme web d'inspection de circuits imprimés, et vérification honnête des résultats.

À la fin, vous aurez une application qui tourne sur un PC ordinaire (sans carte graphique) et qui, à partir d'une
photo de carte électronique :

- trouve les **défauts d'un circuit nu** (piste coupée, court-circuit, morsure, éperon…) et leur donne une gravité ;
- **détecte et compte les composants** d'une carte assemblée et compare ce comptage à une **nomenclature (BOM)** ;
- signale les **anomalies** d'une carte assemblée connue (PatchCore, non supervisé) ;
- **reconnaît** une carte déjà enregistrée dans une bibliothèque ;
- **compare** (expérimental) une carte nue à son fichier de fabrication **Gerber** ;
- **lit** (expérimental) les marquages des circuits intégrés ;
- produit un **rapport PDF**, un export **CSV**, un **historique**, un **tableau de bord**, et un **assistant** qui
  répond aux questions en séparant ce qui est observé de ce qui reste à vérifier.

:::objectif
Objectifs pédagogiques
- Savoir préparer des données d'images sans « fuite » entre entraînement et test.
- Entraîner, évaluer et comparer des détecteurs (YOLO) et des méthodes d'anomalie (PatchCore, PaDiM, EfficientAD).
- Choisir un seuil sur la **validation** et le vérifier sur un **test** jamais utilisé.
- Exporter un modèle en **ONNX** et vérifier qu'il donne les mêmes résultats sur CPU (« parité »).
- Construire une application web (FastAPI) autour de modèles, avec des limites clairement affichées.
:::

## Ce dont vous avez besoin

| Élément | Détail |
|---|---|
| Un PC | Windows 10/11 (testé sur un Ryzen 3 3200U, 2 cœurs, 10 Go de RAM, **sans GPU**). Linux et macOS fonctionnent aussi. |
| Python | 3.12 ou plus récent (testé avec 3.14). |
| Un compte Google | Pour **Google Colab** (GPU T4 gratuit) : tous les entraînements se font là-bas. |
| Navigateur | Chrome, Firefox ou Edge, pour Colab et pour l'interface de la plateforme. |
| Espace disque | ≈ 3 Go (environnement + modèles) ; les gros jeux de données restent sur Colab. |
| Temps | ≈ 2 jours de travail effectif, dont ≈ 6 h de GPU Colab réparties sur plusieurs sessions. |

:::attention
Colab gratuit limite le temps de GPU par jour et coupe les sessions inactives. Gardez l'onglet ouvert pendant un
entraînement et prévoyez d'étaler les notebooks sur plusieurs jours. Si Colab affiche « Too many sessions », fermez
l'ancienne session (Exécution → Gérer les sessions) avant d'en ouvrir une nouvelle.
:::

## Plan du TP

| Partie | Contenu | Durée indicative |
|---|---|---|
| 0 | Installer l'environnement et vérifier qu'il marche | 45 min |
| 1 | Comprendre et préparer les données | 1 h 30 |
| 2 | Détecteur de défauts de cartes nues (YOLO, tuiles, seuils, ONNX) | 6 h GPU + 2 h |
| 3 | Détecteur de composants et vérification de BOM | 1 h 30 GPU + 1 h |
| 4 | Anomalies sur cartes assemblées (PatchCore, PaDiM, EfficientAD) | 30 min GPU (+ 1 h 20 pour EfficientAD) + 1 h |
| 5 | Identification de carte par bibliothèque | 45 min |
| 6 | Comparaison au Gerber (expérimental) | 1 h |
| 7 | Lecture des marquages (OCR, expérimental) | 45 min |
| 8 | La plateforme : serveur, interface, rapports, assistant | 2 h |
| 9 | Valider, documenter, livrer | 1 h |

Chaque étape suit le même modèle : **Objectif**, **À faire** (les commandes), **Explication** (pourquoi on le fait),
**Résultat attendu**, puis une **Vérification** et parfois des **Questions** pour vérifier que vous avez compris.

## Conventions

- Toutes les commandes se tapent dans un terminal ouvert **à la racine du projet** (le dossier `PCB-DEFECT-DS`).
- Sous Windows, on appelle toujours le Python de l'environnement virtuel : `./.venv/Scripts/python.exe -I`.
  L'option `-I` (mode isolé) empêche Python de charger des fichiers parasites du dossier courant.
- Pour raccourcir, on note `PY` cette commande. Dans Git Bash : `PY="./.venv/Scripts/python.exe -I"` puis `$PY script.py`.
  Dans PowerShell, tapez la commande complète.
- Les noms de fichiers sont écrits `comme ceci` ; les menus de Colab comme ceci : **Exécution → Tout exécuter**.

# Partie 0 — L'environnement

## Étape 0.1 — Récupérer le projet

:::objectif
Avoir le code du projet sur votre PC, sur la branche `platform`.
:::

```
git clone <adresse de votre dépôt> PCB-DEFECT-DS
cd PCB-DEFECT-DS
git checkout platform
git log --oneline -5
```

:::explication
Le projet est versionné avec Git. La branche `main` contient les parties 1 et 2 (détection sur cartes nues et
assemblées) ; la branche `platform` ajoute l'application. Travailler sur une branche permet de tout essayer sans
abîmer la version qui marche.
:::

:::verif
`git log` affiche les derniers commits de la plateforme (détecteur de composants C02, assistant, plateforme…).
Si vous partez d'une copie du dossier sans Git, vérifiez simplement que `src/pcbdet`, `app/`, `scripts/` et
`models/` existent.
:::

## Étape 0.2 — Créer l'environnement virtuel

```
py -3.14 -m venv .venv            (ou py -3.12 ; sous Linux : python3 -m venv .venv)
./.venv/Scripts/python.exe -m pip install --upgrade pip
./.venv/Scripts/python.exe -m pip install -r requirements-platform.txt
./.venv/Scripts/python.exe -m pip install -e . --no-deps
```

:::explication
Un **environnement virtuel** isole les paquets du projet de ceux du système : deux projets peuvent ainsi utiliser des
versions différentes de la même bibliothèque. `requirements-platform.txt` fixe des **versions exactes** : c'est ce
qui rend le résultat reproductible. La plateforme n'a **pas besoin de PyTorch** : tous les modèles sont exécutés au
format ONNX par `onnxruntime`, ce qui est beaucoup plus léger. `pip install -e .` installe le paquet `pcbdet`
(le code dans `src/`) en mode « éditable » : une modification du code est prise en compte sans réinstaller.
:::

:::attention
N'installez pas un paquet dont vous n'êtes pas sûr du nom : des paquets malveillants imitent les noms connus
(« typosquatting »). Copiez les noms depuis `requirements-platform.txt`.
:::

## Étape 0.3 — Vérifier l'installation

```
./.venv/Scripts/python.exe -I -m pytest -q tests
```

:::resultat
`28 passed` (le nombre exact peut changer si vous ajoutez des tests). Les tests couvrent le tuilage, les
métriques, l'API de la plateforme, la BOM, l'assistant, le fournisseur Claude optionnel (avec un faux client), le Gerber, l'OCR, le mode haut rappel et les anomalies PCBA.
:::

:::question
1. Pourquoi épingler des versions exactes plutôt que « la dernière version » ?
2. Quel est l'intérêt d'exécuter les modèles en ONNX plutôt qu'en PyTorch sur le poste d'inspection ?
:::

## Étape 0.4 — Organisation du dépôt

| Dossier | Contenu |
|---|---|
| `src/pcbdet/` | le code Python : `data/` (préparation), `train/`, `eval/` (métriques), `infer/` (tuiles, ONNX), `anomaly/` (PatchCore), `service/` (la plateforme) |
| `scripts/` | un script par étape, numérotés : `p1_*` (cartes nues), `p2_*` (cartes assemblées), `plat_*` (plateforme) |
| `colab/` | les notebooks à importer dans Colab (`NB01`… `NB11`) |
| `app/` | le serveur web (`server.py`) et l'interface (`static/index.html`) |
| `models/` | les modèles exportés : `final/` (défauts), `components/`, `pcba/`, `ocr/` |
| `reports/` | rapports, figures, résultats mesurés (`reports/platform/` pour la plateforme) |
| `docs/PLATEFORME.md` | le **document vivant** : décisions, résultats, limites, feuille de route |
| `cours/` | le cours complet (chapitres 00 à 17) qui explique les notions utilisées |
| `var/` | les données de la plateforme (inspections, base SQLite, bibliothèque de cartes) — non versionné |

# Partie 1 — Les données

## Étape 1.1 — Connaître les jeux de données

:::objectif
Savoir d'où viennent les images, ce qu'elles contiennent et sous quelle licence on peut les utiliser.
:::

| Jeu | Contenu | Rôle dans le projet | Licence |
|---|---|---|---|
| DsPCBSD+ (Figshare 24970329) | 10 259 recadrages de cartes nues, 20 276 défauts | entraînement principal | CC BY 4.0 |
| PKU-Market-PCB | 693 photos de 10 cartes nues | entraînement + identification | pas de licence explicite |
| DeepPCB (GitHub) | 1 500 paires image/référence binarisées | entraînement | MIT |
| PCB-Defect (Mendeley) | 230 scans | **test final uniquement** | CC BY 4.0 |
| VisA (Amazon, pcb1–pcb4) | ≈ 4 000 photos de 4 cartes assemblées, normales et anormales, avec masques | anomalies (partie 4) | CC BY 4.0 |
| RF100 « printed-circuit-board » (Hugging Face) | 666 photos de cartes assemblées, 21 types de composants | détecteur de composants (partie 3) | CC BY 4.0 |

:::explication
Un jeu de **test** ne doit servir qu'une fois, à la fin : s'il sert à choisir un modèle ou un seuil, il devient
une deuxième validation et ses chiffres sont trop optimistes. C'est pour cela que PCB-Defect est réservé au test
final et que tous les seuils de ce TP sont choisis sur la validation (ou sur la « moitié A » de VisA).
:::

## Étape 1.2 — Construire les enregistrements et auditer

```
$PY scripts/p1_00_build_records.py        # sources brutes -> un format commun (data/interim/records_*.jsonl)
$PY scripts/p1_01_audit.py                # tailles, échelle, déséquilibre, labels, quasi-doublons
$PY scripts/p1_02_taxonomy_sheets.py      # planches pour vérifier les classes à l'œil
```

:::explication
Chaque source a son propre format d'annotation. On les convertit toutes en **enregistrements** identiques (une ligne
JSON par image : chemin, taille, boîtes, groupe, échelle). L'**audit** mesure ce qu'on a vraiment : tailles des
défauts, nombre par classe, doublons. C'est l'audit qui a révélé, par exemple, que toutes les photos d'une même
carte PKU sont **la même photo** avec des défauts collés numériquement.
:::

:::verif
`reports/audit/` contient les CSV et figures de l'audit, et `reports/audit/leakage.json` le contrôle de fuite.
:::

## Étape 1.3 — Taxonomie, échelle, tuiles, découpage sans fuite

```
$PY scripts/p1_03_prepare_dataset.py      # nettoyage, découpage par carte, tuiles 640 px, export YOLO
```

Ce script applique quatre idées essentielles :

1. **Taxonomie unifiée (11 classes)** : « open », « short », « mouse_bite », « spur », « spurious_copper »,
   « pin_hole », « missing_hole », « hole_breakout », « scratch », deux « corps étrangers ».
2. **Échelle normalisée** : l'image est redimensionnée pour que les pistes fassent ≈ 12 px de large
   (×1,42 pour DsPCBSD+, ×0,5 pour PKU, ×1 pour DeepPCB). Le réseau voit ainsi toujours les défauts à la même taille.
3. **Tuiles de 640 px avec 20 % de recouvrement** : une photo de 3 000 px n'est jamais réduite d'un coup
   (les petits défauts disparaîtraient), elle est découpée.
4. **Découpage par carte** : toutes les images d'une même carte vont dans le même split (entraînement, validation
   ou test). Sinon le test contiendrait des « presque copies » d'images d'entraînement.

:::question
1. Pourquoi réduire une photo de 3 000 px à 640 px fait-il disparaître les défauts de 10 px ?
2. Que se passerait-il si deux photos de la même carte PKU étaient l'une en entraînement, l'autre en test ?
:::

:::attention
Le dossier `src/pcbdet/data/` avait été exclu de Git par erreur (`.gitignore`) : il a été restauré depuis
l'archive `pcb_code.zip` du 9 novembre (décision D-P15). Vérifiez qu'il existe avant de lancer ces scripts.
:::

# Partie 2 — Détecteur de défauts de cartes nues

## Étape 2.1 — Préparer Colab

:::objectif
Entraîner les détecteurs sur un GPU gratuit.
:::

1. Dans **Mon Drive**, créez un dossier `pcb-detection` et déposez-y `pcb_code.zip` et `data_p1_tiles.zip`
   (créés par `scripts/make_colab_package.py`).
2. Sur https://colab.research.google.com : **Fichier → Importer un notebook**, choisissez `colab/NB01_P1_baseline_et_graines.ipynb`.
3. **Exécution → Modifier le type d'exécution → GPU (T4)**, puis **Exécution → Tout exécuter**.
4. Autorisez l'accès à Google Drive. Gardez l'onglet ouvert.

:::explication
Un notebook Colab est une suite de cellules exécutées sur une machine distante. Les poids et résultats sont écrits
sur Drive au fur et à mesure : si Colab coupe, on relance **Tout exécuter** et l'entraînement reprend à la dernière
époque (« resume »).
:::

## Étape 2.2 — Baseline, ablations, modèle final

| Notebook | Expériences | Durée (T4) |
|---|---|---|
| NB01 | E001 baseline YOLO11s (+ graines 43 et 44 pour mesurer la variance) | ≈ 4 h |
| NB02 | YOLO11n, YOLO26s, tête P2 | ≈ 4 h |
| NB03 | augmentations photométriques, 0 % ou 100 % de cartes saines | ≈ 4 h |
| NB04 | « leave-one-source-out » (généralisation à une source jamais vue) | ≈ 3 h |
| NB05 | gros modèles (YOLO11m, RT-DETR-l) | ≈ 5 h |

Le modèle retenu est **E013** : YOLO26s, tuiles de 640 px, 40 époques, SGD, graine 42, **avec toutes les cartes
saines** comme exemples négatifs (moins de fausses alarmes). En local (si vous avez un GPU) :

```
$PY scripts/train.py configs/experiments/E013_yolo26s_negall.yaml
$PY scripts/p1_05_evaluate.py --exp E013 --split val
```

:::explication
Une **ablation** change une seule chose à la fois (taille du modèle, augmentations, négatifs…) pour savoir ce qui
aide vraiment. Les **graines** différentes mesurent le hasard : un écart plus petit que la variance entre graines
n'est pas une vraie amélioration.
:::

## Étape 2.3 — Mesurer correctement

Les métriques utilisées :

- **AP / mAP50** : aire sous la courbe précision-rappel, une boîte est juste si IoU ≥ 0,5 ;
- **« trouvé »** (IoU ≥ 0,1) : le défaut est signalé à peu près au bon endroit — c'est ce qui compte pour un opérateur ;
- **fausses alarmes par image** et **cartes saines en alarme**.

:::resultat
Modèle E013 sur le test interne (cartes jamais vues, 6 476 défauts) : **85,2 %** trouvés avec une bonne boîte,
**89,5 %** à peu près au bon endroit, **0,29** fausse alarme par image, 6 % de cartes saines en alarme. Les
défauts minuscules (< 16 px) restent difficiles : 50 %.
:::

## Étape 2.4 — Seuils par classe et export ONNX

```
$PY scripts/p1_08_export_onnx.py --exp E013   # -> models/final/pcb_detector.onnx (+ .json, _thresholds.json)
$PY scripts/demo.py chemin/vers/carte.jpg --scale auto
```

:::explication
Au lieu d'un seuil unique (0,25), on choisit **pour chaque classe** le seuil le plus haut qui garde **90 % de rappel
en validation**. Les classes faciles ont un seuil haut (peu de fausses alarmes), les classes difficiles un seuil bas.
L'export ONNX est vérifié : même AP que PyTorch (0,8956 contre 0,8956).
:::

:::question
Pourquoi préférer le rappel (ne pas rater de défaut) à la précision dans une inspection de cartes ?
:::

## Étape 2.5 — Le mode « haut rappel » de la plateforme

La plateforme propose une **sensibilité** : « Standard » (seuils par classe ci-dessus) ou « Haut rappel ». En haut
rappel, toutes les détections du modèle (score ≥ 0,01) sont affichées ; celles qui sont sous le seuil standard sont
marquées « haut rappel », dessinées en pointillés, et ne peuvent donner au plus qu'un verdict « À VÉRIFIER ».

:::resultat
Ce qui est mesuré : le **rappel maximal** atteignable en validation par classe (de 84 % pour la rayure à 100 % pour
les trous). Ce qui n'est **pas** mesuré : la précision des détections supplémentaires (les prédictions de validation
ne sont pas sur ce PC). Essai sur une photo DeepPCB : 10/10 défauts trouvés dans les deux modes, et 2 détections en plus
en haut rappel, toutes deux fausses.
:::

# Partie 3 — Composants et nomenclature (BOM)

## Étape 3.1 — Préparer le jeu de composants

:::objectif
Obtenir un jeu de photos de cartes assemblées annotées par type de composant, contrôlé et identifiable.
:::

```
$PY scripts/plat_10_components_data.py
```

:::explication
Le script télécharge le jeu RF100 « printed-circuit-board » (Hugging Face, format parquet), vérifie les sommes
SHA-256 des fichiers, convertit les annotations au format YOLO et **fusionne** deux classes ambiguës
(« Resistor Jumper » → « Resistor », « Capacitor Jumper » → « Capacitor ») : sur la planche d'exemples
`reports/platform/components_ambiguous_classes.jpg`, ce sont les mêmes petits composants annotés par des personnes
différentes. Il calcule aussi une **empreinte** (SHA-256 de tous les fichiers d'étiquettes triés) qui permet de
prouver plus tard que Colab a utilisé exactement le même jeu.
:::

:::verif
`reports/platform/components_dataset_audit.json` : 548 images d'entraînement, 42 de validation, 76 de test ;
19 classes après fusion.
:::

## Étape 3.2 — Générer et lancer le notebook NB10 sur Colab

```
$PY scripts/plat_11_make_colab_components.py
```

1. Importez `colab/NB10_composants.ipynb` dans Colab, GPU T4, **Tout exécuter**.
2. Le notebook essaie de monter Google Drive ; si l'autorisation échoue, il travaille dans `/content` (rien n'est
   perdu tant que la session reste ouverte).
3. Si le jeu n'est pas sur Drive, il le **reconstruit** depuis Hugging Face avec le même code, puis vérifie
   l'empreinte : `DATA_FP_OK = True` doit s'afficher.
4. À la fin, le navigateur télécharge `components_result.zip`.

| Expérience | Ce qui change | Durée (T4) |
|---|---|---|
| C01 | YOLO11s, images 640 px, classes fusionnées | ≈ 17 min |
| C02 | YOLO11s, images **1280 px**, classes fusionnées | ≈ 1 h |
| C03 | YOLO11s, 1280 px, **21 classes d'origine** (Kaggle `kaggle/K01_composants.ipynb`) | ≈ 50 min |
| C04 | **YOLO11m** (modèle plus gros), 1280 px, classes fusionnées (Kaggle, même carnet) | ≈ 1 h 30 |

:::explication
La médiane des composants mesure **8 px** dans une image de 640 px : c'est trop petit pour un détecteur. Passer à
1280 px double la taille apparente. C03 sert à vérifier que la fusion des classes ne fait pas perdre en qualité.
Le choix entre modèles se fait sur la **validation** (erreur de comptage), jamais sur le test.
:::

![Annotations RF100 (gauche) et détections du modèle C04 (droite) sur une image de test](reports/platform/components_example_test.jpg)

## Étape 3.3 — Le bon critère : l'erreur de comptage

Pour la BOM, ce qui compte est le **nombre** de composants par type. Pour chaque classe :
erreur relative = Σ |compté − annoté| / Σ annoté. Le seuil de confiance est choisi sur la validation (celui qui
minimise l'erreur totale), puis appliqué tel quel au test.

:::resultat
| Modèle | mAP50 test | Erreur de comptage test | Temps sur ce PC |
|---|---|---|---|
| C01 (640 px) | 0,370 | 58 % | — |
| C02 (1280 px) | 0,447 | 56 % | 2,2 s / photo |
| C03 (21 classes) | 0,399 | 51 % | — |
| **C04 (YOLO11m), retenu** | **0,511** | **54 %** | **6,7 s / photo** |

Les annotations RF100 sont **incomplètes** (des composants ne sont pas annotés), donc précision et erreur de
comptage sont pessimistes. Le comptage reste **indicatif** : la plateforme l'écrit à côté de chaque résultat BOM.
:::

## Étape 3.4 — Installer le modèle et vérifier la parité CPU

1. Décompressez `components_result.zip` ; copiez `component_detector.onnx` et `component_detector.json` dans
   `models/components/`, et les courbes dans `reports/platform/components_training/`.
2. Lancez la vérification :

```
$PY scripts/plat_12_components_cpu_check.py
```

:::verif
`reports/platform/components_cpu_check.json` : l'erreur de comptage calculée sur CPU (ONNX) doit être très proche
de celle de Colab (ici 56,7 % contre 56,0 %). Un grand écart signalerait une différence de prétraitement
(redimensionnement, interpolation, ordre des couleurs).
:::

:::attention
Bogue trouvé à cette étape : le redimensionnement 640 → 1280 utilisait une interpolation différente de celle de
l'entraînement (INTER_AREA au lieu de INTER_LINEAR pour un agrandissement). C'est exactement le genre d'écart
que la vérification de parité permet de voir.
:::

## Étape 3.5 — La vérification de BOM

Une BOM est un CSV avec, par ligne, un repère (R1, C5, U2…) ou un type et une quantité. Exemple :

```
Designator,Quantity,Type
"R1,R2,R3",3,resistor
C1-C10,10,capacitor
U1,1,ic
```

:::explication
La plateforme convertit chaque ligne en type canonique (par le préfixe du repère : R = résistance, C = condensateur,
U = circuit intégré…), compte les composants détectés du même type **avec le seuil choisi sur la validation**
(0,20), puis classe chaque type : OK, manquant, en trop, non vérifiable sur image (valeur en ohms, référence exacte).
:::

:::attention
Bogue trouvé en test de bout en bout : la BOM utilisait d'abord un seuil fixe de 0,5, et trouvait 0 résistance sur
une carte qui en a 29. Les petits composants ont des scores plus bas : il faut le même seuil que le comptage.
:::

# Partie 4 — Anomalies sur cartes assemblées

## Étape 4.1 — Le principe

:::explication
Une méthode d'**anomalie** n'apprend que des cartes **normales** : elle n'a pas besoin d'exemples de défauts,
ce qui permet de l'utiliser dès le premier jour sur une nouvelle carte.
- **PatchCore** : un réseau pré-entraîné (WideResNet50) décrit chaque petit carré (patch) de l'image par un vecteur.
  On garde une « banque mémoire » des vecteurs des cartes normales, réduite par **coreset** (on garde les patchs
  les plus différents les uns des autres). Le score d'un patch de test = distance à son plus proche voisin dans la
  banque ; le score de l'image = le maximum.
- **PaDiM** : une loi gaussienne par position de l'image ; score = distance de Mahalanobis.
- **EfficientAD** : un petit réseau « élève » apprend à imiter un réseau « professeur » sur les cartes normales ;
  là où il n'y arrive pas, c'est anormal.
:::

![Les types d'anomalies de VisA (images de la partie 2)](reports/figures/p2_visa_anomaly_types.jpg)

### Le cœur de PatchCore en 8 lignes (`src/pcbdet/service/pcba.py`)

```
def nn_dist(q, bank, bank_sq, chunk=512):
    out = np.empty(len(q), np.float32)
    for i in range(0, len(q), chunk):                    # par paquets : la RAM reste faible
        qq = q[i:i + chunk]
        # |a-b|² = |a|² - 2 a·b + |b|²  : un seul produit matriciel au lieu d'une boucle
        d2 = (qq*qq).sum(1, keepdims=True) - 2.0 * qq @ bank.T + bank_sq[None, :]
        out[i:i + chunk] = np.sqrt(np.maximum(d2.min(1), 0.0))   # distance au plus proche voisin
    return out
```

:::explication
`q` contient les 32 × 32 = 1 024 vecteurs (patchs) de la photo, `bank` les ≈ 9 000 vecteurs normaux du produit
(coreset 1 %). Pour chaque patch on garde la distance au voisin normal le plus proche : la **carte d'anomalie**
(32 × 32, agrandie et lissée) ; son maximum est le **score de l'image**. `bank_sq` (les normes au carré) est calculé
une fois au chargement. Le `np.maximum(…, 0)` évite la racine d'un nombre très légèrement négatif dû aux arrondis.
:::

:::question
1. Pourquoi le score de l'image est-il le **maximum** des patchs et pas la moyenne ?
2. Avec une banque 10 fois plus petite (1 % au lieu de 10 %), le calcul est 10 fois plus rapide. Que risque-t-on ?
   Comparez P10 et P01 dans les résultats de l'étape 4.3.
:::

## Étape 4.2 — Générer et lancer NB11

```
$PY scripts/plat_22_make_colab_pcba.py     # -> colab/NB11_anomalies_pcba.ipynb (code inclus, pas de Drive)
```

1. Importez `NB11_anomalies_pcba.ipynb` dans Colab, GPU T4, **Tout exécuter**.
2. Le notebook télécharge VisA (1,9 Go) depuis Amazon S3, puis lance `scripts/plat_20_pcba_anomaly.py`
   (PatchCore 10 %, PatchCore 1 %, PaDiM, export ONNX) — ≈ 30 à 45 min.
3. Le navigateur télécharge `pcba_result.zip`.
4. Ensuite seulement, il installe `anomalib` et lance EfficientAD (`scripts/plat_21_efficientad.py`), puis
   télécharge `pcba_efficientad.zip`. EfficientAD prend ≈ 20 min par produit (≈ 1 h 20) : si le quota de GPU est
   limité, lancez-le **un autre jour** avec `colab/NB11b_efficientad.ipynb` (EfficientAD seul, résultats enregistrés
   après chaque produit ; généré par `plat_22_make_colab_pcba.py --effad-only`).
5. Si un téléchargement automatique ne démarre pas : panneau **Fichiers** (icône dossier à gauche) → clic droit sur le
   zip → **Télécharger**. C'est arrivé pendant ce projet avec `pcba_result.zip` (151 Mo).

:::explication
Protocole identique à la partie 2 : apprentissage sur les cartes normales de l'entraînement, seuils choisis sur la
**moitié A** du test, résultats donnés sur la **moitié B** (jamais utilisée pour régler quoi que ce soit).
PatchCore 1 % garde 10 fois moins de patchs que PatchCore 10 % : c'est la version qui tient sur un petit CPU.
EfficientAD vient en dernier parce que l'installation d'anomalib peut changer les versions des autres paquets.
:::

:::attention
Problèmes rencontrés et corrigés : (1) l'inversion en lot de 1 024 matrices 200×200 sur GPU (PaDiM) plantait
(« illegal memory access » dans MAGMA) → l'inversion se fait sur CPU ; (2) anomalib 2.x refuse la taille de modèle
sous forme de texte (« s ») → il faut l'énumération `EfficientAdModelSize.S`.
:::

## Étape 4.3 — Installer et vérifier sur CPU

```
$PY scripts/plat_23_install_pcba.py --zip "%USERPROFILE%/Downloads/pcba_result.zip"
```

:::explication
Le script copie le réseau (ONNX, partagé par les 4 produits) et une banque mémoire par produit
(`models/pcba/pcb1…pcb4/bank.npy`), puis **refait le calcul sur CPU** pour des images dont Colab a enregistré le
score : l'écart relatif doit être < 1 %. Il passe aussi une photo complète par produit dans le module pour vérifier
la reconnaissance du produit et produire `reports/platform/pcba/demo_pcbX.jpg`.
:::

:::resultat
Moitié B du test VisA (jamais utilisée pour régler), 4 produits ; seuil choisi sur la moitié A (≈ 5 % de fausses alarmes
sur les cartes normales de A). I-AUROC : 1 = parfait, 0,5 = hasard.

| Méthode | pcb1 | pcb2 | pcb3 | pcb4 | Moyenne | Rappel au seuil | Fausses alarmes au seuil |
|---|---|---|---|---|---|---|---|
| PatchCore 10 % (référence) | 0,961 | 0,927 | 0,955 | 0,995 | 0,959 | 85 % | 8,5 % |
| **PatchCore 1 % (déployé)** | **0,968** | **0,931** | **0,960** | **0,995** | **0,963** | **83 %** | **7,5 %** |
| PaDiM | 0,843 | 0,865 | 0,849 | 0,991 | 0,887 | 57 % | 6 % |
| EfficientAD-S (anomalib) | non exécuté : quota GPU gratuit de Colab épuisé le 27/11 pendant le 1er produit (notebook prêt : `colab/NB11b_efficientad.ipynb`) | | | | | | |

- Partie 2 (référence E100, PatchCore 10 %) : 0,964 → résultat reproduit.
- **Parité CPU** : 16 images, écart relatif maximal entre PyTorch (GPU, Colab) et ONNX (CPU, ce PC) : **0,01 %**.
- **Reconnaissance du produit** : 4 photos complètes sur 4 attribuées au bon produit. Une carte synthétique quelconque est
  rejetée (« produit inconnu ») — testé dans `tests/test_new_modules.py`.
- **Temps sur ce PC** : ≈ 1,1 s pour une image 256 px, ≈ 2,5 s pour une photo complète (reconnaissance comprise).
- Photo de démonstration pcb1 : score 1,03 sous le seuil 1,10 → **manquée** (le rappel au seuil n'est que 69 % sur pcb1).
:::

![Inspection complète d'une carte pcb3 : produit reconnu, zone A1 (broches tordues) et carte de chaleur](reports/platform/guide/annotee_pcba_anomalie.jpg)

## Étape 4.4 — Reconnaître le produit

Un modèle d'anomalie ne connaît qu'**un** produit. La plateforme calcule, pour chaque produit appris, la distance
médiane des patchs de la photo à sa banque. La photo est attribuée au produit le plus proche **seulement** si cette
distance est sous une limite mesurée sur Colab (à mi-chemin entre les cartes normales de ce produit et les photos
des autres produits). Sinon : « produit inconnu », et aucun verdict d'anomalie n'est donné.

## Étape 4.5 — Redresser une photo tournée sur la carte identifiée

PatchCore ne connaît que le **cadrage** de ses photos d'apprentissage : la même carte tournée de 12° devient
« produit inconnu », et une rotation de 5° suffit à faire sortir une carte normale en fausse alarme. Or
l'identification (partie 5) calcule déjà la transformation photo → référence. On s'en sert pour redresser la photo
**avant** PatchCore (`service/pcba.py`, `needs_alignment` et `__call__`) :

```
def framing_change(M, photo_hw, ref_wh):     # M : pixels photo -> pixels référence
    rotation = atan2(M[1,0], M[0,0])          # lue en pixels : angles intacts
    echelle  = sqrt(|det(M[:, :2])|) * sqrt(W*H / (Wr*Hr))   # carte / cadre
    decalage = écart entre le centre de la photo ramené et le centre de la réf.

if rotation > 3° or |echelle - 1| > 10 % or decalage > 8 % (ou produit inconnu) :
    img_ref = cv2.warpAffine(photo, M, (Wr, Hr), borderMode=cv2.BORDER_REPLICATE)
    ... PatchCore sur img_ref, puis la carte d'anomalie revient sur la photo :
    m_photo = cv2.warpAffine(m_ref, M, (W, H), flags=cv2.WARP_INVERSE_MAP)
```

:::explication
**Pourquoi « seulement si nettement différent » ?** Les seuils et l'AUROC 0,963 ont été mesurés sur des photos de
la station, **sans** redressement. Une photo cadrée comme la référence garde donc exactement le comportement mesuré ;
on ne change que ce qui, de toute façon, ne marchait pas. Si aucun produit ne reconnaît la photo, on réessaie
redressé. Limite honnête : même des photos de la station dépassent parfois 3° (2 photos d'anomalie sur 4 dans
l'essai, dont une photo pcb1 retournée de 180° par rapport à la référence) ; elles sont alors redressées. Mesuré
ensuite sur 396 photos jamais vues (tableau plus bas) : cela double les fausses alarmes des photos de station.

**Piège rencontré** : la référence est enregistrée à 0,72 × la résolution des photos. Mesurée en pixels, l'échelle
valait 0,72 pour une photo parfaitement cadrée → tout était redressé. D'où l'échelle relative au cadre. Second piège :
normaliser x et y séparément (images non carrées) déforme les angles (19° mesurés pour 12°) ; l'angle se lit donc en
pixels. Ces deux bogues ont été trouvés par le test `test_pcba_rotated_photo_is_judged_after_alignment...`.
:::

Évaluation : `python -I scripts/plat_24_pcba_alignment_eval.py` (≈ 8 min). 4 produits × (photo d'anomalie +
photo normale) × 9 cadrages (rotations 0 à 180°, ×0,7 à ×1,15, luminosité).

| 72 cas | sans redressement | avec |
|---|---|---|
| Anomalies jugées | 15 / 36 | **36 / 36** |
| Anomalies détectées | 13 / 36 | **34 / 36** |
| Normales jugées CONFORME | 5 / 36 | **35 / 36** |

:::attention
Les « normales » sont la photo de référence (image d'entraînement) et les rotations sont numériques : ce test
montre que le redressement **ne crée pas** de fausses alarmes sur ces cas, pas le taux de fausses alarmes sur des
photos jamais vues. Une photo prise en biais (perspective) n'est pas corrigée.
:::

Le vrai test sur photos **jamais vues** : la moitié B de VisA (396 photos, jamais utilisées pour les banques ni les
seuils), récupérée avec un notebook Colab sur **CPU** (`colab/NB12_visa_moitie_B.ipynb`), puis analysée sur ce PC
par `python -I scripts/plat_26_pcba_alignment_halfB.py` (≈ 80 min ; relancer la commande reprend là où elle
s'est arrêtée). Chaque photo est analysée telle quelle (station) et après un recadrage aléatoire (rotation ±30°,
parfois 90/180/270°, zoom, luminosité).

| 396 photos | jugées | anomalies trouvées | fausses alarmes |
|---|---|---|---|
| Station, sans redressement | 393 | 81,6 % | 7,5 % |
| Station, avec (politique déployée) | 393 | 88,8 % | 14,5 % |
| Recadrée, sans redressement | 131 | 35,2 % | 26 % |
| Recadrée, avec | **396** | **91,8 %** | 32 % |

:::attention
Résultat honnête et mitigé : le redressement fait **juger** toutes les photos et retrouve les anomalies, mais les
fausses alarmes montent. Pour pcb3 et pcb4 elles restent vers 10 % ; pour pcb1 (34–40 %) et pcb2 (jusqu'à 70 %)
elles sont trop hautes.
:::

Première idée de correctif : les seuils ont été choisis sur des photos **non redressées** ; on les choisit donc à
nouveau, avec la même règle (5 % de fausses alarmes), sur les photos **redressées** de la moitié A
(`colab/NB13_visa_moitie_A.ipynb` sur Colab CPU, puis `python -I scripts/plat_27_pcba_aligned_thresholds.py`).
Vérification sur la moitié B, photos recadrées : fausses alarmes 32 % → 3,5 %… mais anomalies trouvées 92 % → 44 %,
et seulement 10 % / 12 % pour pcb1 / pcb2.

:::explication
**Pourquoi le seuil ne suffit pas.** Un seuil ne fait que déplacer le compromis entre fausses alarmes et anomalies
manquées ; il ne peut pas séparer des scores qui se chevauchent. L'I-AUROC mesure justement cette séparation, sans
seuil : sur les photos redressées de la moitié A, 0,79 pour pcb1 et 0,69 pour pcb2 (0,91 et 0,96 pour pcb3, pcb4).
Ce sont les **scores** de pcb1 et pcb2 redressés qui sont mauvais. Les nouveaux seuils n'ont donc pas été déployés :
dans un outil d'inspection, une fausse alarme coûte une vérification, une anomalie manquée part chez le client.
Pistes : apprendre les banques avec des photos redressées, ou redresser moins souvent pcb1.
:::

Dans l'interface : onglet **Cartes**, ajoutez `samples/03_pcba_pcb3_broches_tordues.jpg` (type assemblée), puis
inspectez `samples/07_identification_pcb3_tournee.jpg` : carte identifiée, photo redressée (rotation ≈ 12°,
échelle 1,25), « À VÉRIFIER », zone A1 sur les broches tordues.

:::question
1. Pourquoi ne faut-il pas appliquer la banque mémoire de pcb1 à une photo de pcb3 ?
2. Que montre la carte de chaleur, et que ne montre-t-elle pas ?
3. Pourquoi ne redresse-t-on pas **toutes** les photos identifiées, alors que cela améliorerait certains scores ?
:::

# Partie 5 — Identification de carte

## Étape 5.1 — La bibliothèque

Dans l'interface, onglet **Cartes** : ajoutez une photo de référence, un nom, une révision et, si vous voulez, une
BOM et le type (nue / assemblée). Lors d'une inspection, la photo est comparée à toutes les références.

:::explication
On cherche des **points caractéristiques** (ORB) dans les deux images, on les apparie, puis on garde seulement les
appariements compatibles avec une même transformation géométrique (**RANSAC** sur une homographie). Une vraie
correspondance donne des centaines de points « cohérents » (inliers) ; une autre carte n'en donne que quelques-uns.
:::

## Étape 5.2 — Évaluer

```
$PY scripts/plat_02_identify_eval.py
```

:::resultat
Sur PKU : 4 cartes en bibliothèque, 24 photos de cartes connues → **24/24 reconnues** (au moins 678 inliers) ;
24 photos de 2 cartes inconnues → **24/24 rejetées** (au plus 11 inliers). ≈ 1 s par requête sur ce PC.
:::

# Partie 6 — Comparaison au Gerber (expérimental)

## Étape 6.1 — Le principe

Le fichier **Gerber** (RS-274X) décrit le cuivre exactement comme il doit être fabriqué. Comparer la photo d'une carte
nue à ce plan permet de signaler **tout** écart, même d'un type que le détecteur n'a jamais appris.

1. **Lecture et dessin du Gerber** (`src/pcbdet/service/gerber.py`, sans bibliothèque externe) : ouvertures C, R, O, P,
   tracés droits et arcs (G01/G02/G03), flashs (D03), régions (G36/G37), polarité claire/sombre (LPC/LPD).
2. **Segmentation du cuivre** sur la photo : seuil d'Otsu à **deux niveaux** (fond / substrat / cuivre), sur
   plusieurs canaux et dans les deux polarités.
3. **Recalage** photo → plan : ECC (corrélation) avec une homographie, du grossier au fin, en essayant les 4 rotations.
4. **Différence avec tolérance** (0,10 mm) : cuivre manquant (coupure, morsure) et cuivre en trop (court-circuit, éperon).

:::attention
Premier essai : un seul seuil d'Otsu séparait le **fond** de la carte au lieu du **cuivre** du substrat, et
l'alignement échouait. D'où le seuil à deux niveaux. Autre correction : si l'affinage échoue, on garde l'alignement
grossier au lieu de tout perdre.
:::

![Carte synthétique : plan Gerber, « photo » avec défauts injectés, écarts trouvés](reports/platform/gerber/synthetic_board_0.jpg)

### La différence avec tolérance (`src/pcbdet/service/gerber.py`)

```
k = max(1, round(tol_mm * px_per_mm))                     # tolérance en pixels du plan
ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*k+1, 2*k+1))
d_in, d_out = cv2.erode(D, ker) > 0, cv2.dilate(D, ker) > 0   # cuivre du plan, rétréci / élargi
p = photo_cu > 0                                         # cuivre de la photo, recalé sur le plan
missing = d_in & ~p & valid      # cuivre sûr sur le plan, absent de la photo
extra   = p & ~d_out & valid     # cuivre sur la photo, loin de tout cuivre du plan
```

:::explication
Une photo n'est jamais parfaitement alignée et les bords des pistes sont flous. On ne compare donc pas pixel par
pixel : on **rétrécit** le cuivre du plan (érosion) pour savoir où il doit **sûrement** y avoir du cuivre, et on
l'**élargit** (dilatation) pour savoir où il ne doit **sûrement pas** y en avoir. Seuls les écarts hors de cette bande
de tolérance comptent ; une ouverture morphologique puis les composantes connexes donnent les zones G1, G2…, gardées
si leur aire dépasse 0,02 mm². `valid` exclut ce qui sort du champ de la photo.
:::

## Étape 6.2 — Évaluer sur des cartes synthétiques

```
$PY scripts/plat_30_gerber_synthetic.py --n 30
$PY scripts/plat_30_gerber_synthetic.py --n 30 --tol 0.05 --min-area 0.01 --tag _tol005
```

:::resultat
30 cartes synthétiques (la moitié « difficiles » : sérigraphie blanche, flou, bruit, photo tournée de 90° ou 180°),
10 défauts injectés par carte. Les 30 cartes sont correctement alignées (corrélation ECC ≥ 0,99), ≈ 1,5 s par carte.

| Défauts | Tolérance 0,10 mm (par défaut) | Tolérance 0,05 mm |
|---|---|---|
| grands, cartes simples (coupure 0,25–0,5 mm / îlot Ø 0,5–0,9 mm) | 91 % / 93 % | 91 % / 93 % |
| grands, cartes difficiles | 100 % / 100 % | 100 % / 100 % |
| petits (morsure r 0,12–0,18 mm / éperon 0,15–0,2 mm) | 7 % / 0 % | 33–37 % / 17–27 % |
| fausses alarmes par carte (simples / difficiles) | 0 / 2,4 | 0 / 2,7 |

Les fausses alarmes des cartes difficiles viennent de la **sérigraphie** blanche, confondue avec du cuivre.
:::

:::explication
Aucun jeu public ne fournit à la fois les Gerber et des photos des mêmes cartes réelles : la méthode n'est donc
validée que sur des cartes **synthétiques** (un vrai Gerber écrit par le script, une « photo » fabriquée avec défauts
injectés, rotation, perspective, flou, bruit, sérigraphie). C'est un résultat **optimiste**. Avant tout usage réel,
il faut quelques cartes réelles avec leur Gerber.
:::

:::question
Pourquoi une tolérance plus petite trouve-t-elle plus de petits défauts mais donne-t-elle plus de fausses alarmes ?
:::

# Partie 7 — Lecture des marquages (OCR, expérimental)

## Étape 7.1 — Les modèles

```
mkdir -p models/ocr && cd models/ocr
curl -L -O https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/text_detection_ppocr/text_detection_en_ppocrv3_2023may.onnx
curl -L -O https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/text_recognition_crnn/text_recognition_CRNN_EN_2021sep.onnx
cd ../..
```

:::explication
Deux modèles du « model zoo » officiel d'OpenCV (licence Apache-2.0), exécutés par OpenCV lui-même (aucun paquet en
plus) : **PP-OCRv3** trouve les lignes de texte, **CRNN** les lit (lettres et chiffres, décodage CTC). La plateforme
découpe chaque circuit intégré détecté, essaie les **4 orientations** et garde celle que le lecteur lit avec la
plus grande confiance (un texte à l'envers donne une confiance faible).
:::

![Exemples de puces synthétiques (références réelles, orientation au hasard ; à droite, cas « difficiles »)](reports/platform/guide/ocr_puces_synthetiques.jpg)

### Le décodage CTC (`src/pcbdet/service/ocr.py`)

```
z = rec.forward()[:, 0, :]                   # 24 pas de temps × 37 scores (blanc + 0-9 + a-z)
p = softmax(z)                               # probabilités par pas de temps
k = p.argmax(1)                              # meilleur symbole à chaque pas
texte = [VOCAB[c-1] for i, c in enumerate(k) if c != 0 and (i == 0 or c != k[i-1])]
confiance = p.max(1).mean()
```

:::explication
Le CRNN lit la bande de texte de gauche à droite en 24 « pas » et donne à chaque pas un symbole ou un **blanc**.
Le décodage **CTC glouton** supprime les répétitions (« LLM33558 » → « LM358 ») puis les blancs ; un blanc entre deux
lettres identiques permet d'écrire « 33 ». La **confiance** (moyenne des probabilités maximales) sert à choisir
l'orientation : un texte à l'envers donne des probabilités hésitantes, donc une confiance basse.
:::

## Étape 7.2 — Évaluer

```
$PY scripts/plat_31_ocr_check.py --n 60
```

:::resultat
60 puces synthétiques (références réelles du type LM358, ATMEGA328P, date et lot), la moitié « difficiles »
(encre grise peu contrastée, reflet, flou, boîtier de 40 à 90 px), orientations au hasard.

| | Caractères justes | Lignes exactes | Puces droites | Puces tournées |
|---|---|---|---|---|
| simples | 78 % | 77 % | 100 % | 76 % |
| difficiles | 38 % | 23 % | 58 % | 33 % |

Sans la recherche d'orientation, les puces tournées tombaient à 30 % de caractères justes (cas simple).
:::

:::attention
Modèles généraux, **non entraînés sur des marquages de puces** (gravure laser peu contrastée, reflets). Le seul jeu
de marquages réels trouvé est sous accord de confidentialité : l'évaluation est donc synthétique. Il faut que le
boîtier mesure au moins 40 px sur la photo : sur les photos RF100 (640 px), les circuits intégrés sont trop petits
et la plateforme l'indique (« boîtier trop petit »).
:::

# Partie 8 — La plateforme

## Étape 8.1 — Lancer le serveur

```
./.venv/Scripts/python.exe -I app/server.py              # ouvre http://127.0.0.1:8000
./.venv/Scripts/python.exe -I app/server.py --no-browser --port 8000
```

:::explication
`app/server.py` est une application **FastAPI** : elle sert l'interface (`app/static/index.html`) et une API REST.
Les modèles sont chargés une seule fois au démarrage (`src/pcbdet/service/pipeline.py`, classe `Platform`).
Les inspections sont enregistrées dans `var/` : l'image d'origine, le résultat JSON, et une ligne dans une base
**SQLite** (`var/platform.db`) qui sert à l'historique et au tableau de bord.
:::

![L'interface : résultat d'une inspection de carte nue avec son Gerber](reports/platform/guide/screenshot_resultat_carte_nue.jpg)

![Image annotée produite par la plateforme : défauts (boîtes colorées) et écarts au Gerber (G1, G2…)](reports/platform/guide/annotee_carte_nue_gerber.jpg)

## Étape 8.2 — Le déroulement d'une inspection

| Étape | Module (fichier) | Ce qu'il fait |
|---|---|---|
| 1 | `identify.py` | reconnaît la carte dans la bibliothèque (ORB + RANSAC) ; récupère sa BOM et son type |
| 2 | `components.py` | détecte les composants (YOLO, ONNX) ; en mode « Automatique », ≥ 3 composants sûrs → carte assemblée |
| 3a | `defects.py` | carte nue : défauts (E013, tuiles), gravité, verdict ; sensibilité standard ou haut rappel |
| 3b | `pcba.py` | carte assemblée : anomalies PatchCore du produit reconnu, carte de chaleur, zones A1, A2… |
| 3c | `ocr.py` | carte assemblée : marquages des circuits intégrés (expérimental) |
| 4 | `gerber.py` | si un Gerber est fourni et la carte est nue : écarts au plan G1, G2… (expérimental) |
| 5 | `bom.py` | compare la BOM au comptage |
| 6 | `pipeline.py` | verdict global = le plus grave des verdicts (CONFORME < À VÉRIFIER < NON CONFORME) |

:::explication
Le **routage** est essentiel : le détecteur de défauts n'a appris que des cartes **nues** ; sur une carte assemblée
ses résultats n'auraient aucun sens (décision D-P04). Chaque module dit s'il est disponible et pourquoi ; rien n'est
deviné quand un modèle manque.
:::

## Étape 8.3 — Faire une inspection

1. Onglet **Inspection** : déposez une photo, choisissez le type (Automatique), l'échelle (Auto), la sensibilité,
   éventuellement une BOM (CSV) et un Gerber.
2. Cliquez **Analyser**. Le résultat affiche : verdict, chiffres clés, image annotée (cases à cocher défauts /
   composants / étiquettes / anomalies), un tableau par module, la BOM, et l'assistant.
3. **Rapport PDF** et **Export CSV** en haut du résultat.
4. Onglets **Historique** (toutes les inspections, export CSV global) et **Tableau de bord** (verdicts,
   défauts par type, temps d'analyse).

:::verif
Sur la carte de démonstration assemblée (`var/inspections/…/original.jpg`, issue du test RF100) avec la BOM de
démonstration : type « assemblée », verdict « À VÉRIFIER », ≈ 300 composants, tableau BOM avec l'avertissement sur
la fiabilité du comptage (≈ 56 %).
:::

## Étape 8.4 — L'assistant

L'assistant répond à partir des **résultats des modèles** (jamais d'invention), en trois parties : **observé**,
**interprétation**, **à vérifier**. Par défaut il fonctionne **en local**, par règles. Un fournisseur **Claude**
(vision) est prêt mais **désactivé** : la photo d'une carte peut être confidentielle.

```
./.venv/Scripts/python.exe -m pip install anthropic
set ANTHROPIC_API_KEY=...          (PowerShell : $env:ANTHROPIC_API_KEY="...")
set PCB_ASSISTANT=claude
```

:::attention
N'activez Claude que si vous acceptez d'envoyer les photos à l'API. En cas d'erreur, l'assistant revient tout seul
à la réponse locale et l'indique.
:::

## Étape 8.5 — L'API (pour automatiser)

| Méthode | Route | Rôle |
|---|---|---|
| GET | `/api/info` | état des modules |
| POST | `/api/analyze` | multipart : `image`, `board_type`, `scale`, `identify`, `sensitivity`, `bom` (fichier), `gerber` (fichier) |
| GET | `/api/inspections` · `/api/inspections/{id}` | historique, détail |
| GET | `/api/inspections/{id}/report.pdf` · `/findings.csv` · `/annotated.jpg` | rapports |
| POST | `/api/inspections/{id}/bom` · `/ask` | ajouter une BOM, poser une question |
| GET | `/api/stats` · `/api/export.csv` | tableau de bord, export global |
| GET/POST/DELETE | `/api/boards` | bibliothèque de cartes |

Exemple avec curl :

```
curl -F image=@carte.jpg -F board_type=auto -F sensitivity=standard http://127.0.0.1:8000/api/analyze
```

:::question
Le champ du fichier image s'appelle `image`. Que renvoie l'API si on l'appelle `file` ? (Réponse : une erreur 422,
« champ manquant » — c'est ce qui s'est produit pendant les tests.)
:::

# Partie 9 — Valider, documenter, livrer

## Étape 9.1 — Les règles d'honnêteté

1. **Ne jamais inventer un chiffre.** Chaque résultat de ce TP vient d'un script et d'un fichier JSON dans
   `reports/platform/`.
2. Choisir les seuils et les modèles sur la **validation** ; le **test** sert une seule fois.
3. Séparer ce qui est **implémenté et mesuré**, ce qui est **expérimental** (mesuré seulement sur des données
   synthétiques) et ce qui est **prévu**.
4. Toujours vérifier la **parité** entre l'entraînement (Colab, PyTorch) et le déploiement (CPU, ONNX).
5. Écrire chaque décision dans `docs/PLATEFORME.md` avec sa raison (D-P01, D-P02…).

## Étape 9.2 — Tableau récapitulatif

| Module | Statut | Résultat mesuré | Fichier de preuve |
|---|---|---|---|
| Défauts carte nue (E013) | implémenté | 85,2 % trouvés (bonne boîte), 0,29 fausse alarme / image | `reports/rapport_partie1.md` |
| Mode haut rappel | implémenté | rappel max. validation 84–100 % ; précision non mesurée | `models/final/pcb_detector_thresholds.json` |
| Composants (C04) | implémenté, comptage indicatif | mAP50 test 0,511 ; erreur de comptage 54 % ; 6,7 s / photo | `reports/platform/components_cpu_check.json` |
| BOM | implémenté | dépend du comptage | — |
| Identification | implémenté | 24/24 reconnues, 24/24 inconnues rejetées | `reports/platform/identify_eval_pku.json` |
| Anomalies PCBA | implémenté (4 produits VisA) | I-AUROC 0,963 (moitié B, 4 produits) ; 83 % des anomalies au seuil, 7,5 % de fausses alarmes ; parité CPU 0,01 % | `reports/platform/pcba/` |
| Gerber | expérimental | synthétique : écarts ≥ 0,25 mm trouvés à 91–100 %, petits 0–7 % ; 0 à 2,4 fausses alarmes / carte | `reports/platform/gerber/` |
| OCR marquages | expérimental | synthétique : 78 % des caractères (simples), 38 % (difficiles) ; non testé sur de vraies puces | `reports/platform/ocr/` |
| Assistant local | implémenté | — | `tests/test_platform.py` |
| Assistant Claude | prêt, désactivé | testé avec un faux client seulement | `tests/test_platform.py` |

## Étape 9.3 — Livrer

```
$PY -m pytest -q tests                     # tout doit passer
git status                                 # rien d'oublié ?
git add -A && git commit -m "…"            # sur la branche platform
```

:::attention
Ne poussez pas (`git push`) avant d'avoir relu ; ne versionnez jamais de clé d'API ni de données personnelles.
:::

# Annexes

## A. Dépannage

| Symptôme | Cause | Solution |
|---|---|---|
| Colab : « Too many sessions » | une ancienne session tourne encore | Exécution → Gérer les sessions → arrêter l'ancienne |
| Colab : la fenêtre d'autorisation de Drive ne s'ouvre pas | fenêtre surgissante bloquée | autoriser les pop-ups, ou travailler sans Drive (notebooks NB10/NB11 le permettent) |
| Colab se déconnecte | inactivité ou quota | rouvrir et **Tout exécuter** (reprise) ; étaler sur plusieurs jours |
| « Cannot connect to GPU backend » | quota GPU gratuit du jour épuisé | attendre le lendemain (≈ 24 h) ; ne pas lancer sans GPU |
| `files.download` ne télécharge rien | téléchargement bloqué par le navigateur | panneau Fichiers → clic droit → Télécharger |
| « illegal memory access » (MAGMA) | bogue de l'inversion en lot sur GPU | inverser sur CPU (`torch.linalg.inv(cov.double().cpu())`) |
| `ValueError: 's' is not a valid EfficientAdModelSize` | anomalib 2.x | `EfficientAdModelSize.S` |
| API : erreur 422 | mauvais nom de champ | le fichier s'appelle `image` |
| Console Windows : `UnicodeEncodeError` | console en cp1252 | afficher en ASCII ou `set PYTHONIOENCODING=utf-8` |
| Parité CPU ≠ Colab | prétraitement différent | comparer redimensionnement, interpolation, BGR/RGB, normalisation |

## B. Glossaire

| Terme | Définition |
|---|---|
| IoU | aire de l'intersection / aire de l'union de deux boîtes |
| mAP50 | précision moyenne (aire sous la courbe précision-rappel), boîte juste si IoU ≥ 0,5, moyenne sur les classes |
| Rappel | part des vrais défauts trouvés |
| Précision | part des alarmes qui sont de vrais défauts |
| I-AUROC | capacité à classer les images anormales au-dessus des normales (1 = parfait, 0,5 = hasard) |
| Coreset | sous-ensemble représentatif choisi par « k-centres glouton » |
| ONNX | format standard de réseau de neurones, exécutable sans PyTorch |
| Parité | même résultat entre l'entraînement et le déploiement |
| Homographie | transformation qui relie deux vues d'un plan (rotation, perspective, échelle) |
| ECC | « enhanced correlation coefficient » : méthode de recalage par corrélation |
| CTC | décodage de séquences de caractères sans alignement lettre par lettre |
| BOM | « bill of materials » : liste des composants d'une carte |

## C. Où trouver quoi

| Pour… | Regardez |
|---|---|
| comprendre une décision | `docs/PLATEFORME.md`, section 7 (D-P01…) |
| un résultat chiffré | `docs/PLATEFORME.md`, section 9, et les JSON de `reports/platform/` |
| le cours sur une notion | `cours/` (ex. `12_anomalies_patchcore.md`, `05_mesurer_les_performances.md`) |
| reprendre le travail | `PROGRESS.md` |

## D. Corrigé des questions

| Étape | Réponse |
|---|---|
| 0.3 (1) | Une nouvelle version peut changer un comportement (prétraitement, arrondis, API) : les résultats ne seraient plus reproductibles et le code pourrait casser sans qu'on ait rien modifié. |
| 0.3 (2) | ONNX Runtime est léger (≈ 50 Mo contre ≈ 1 Go pour PyTorch), démarre vite, est optimisé pour le CPU et fige le réseau : ce qui est déployé est exactement ce qui a été vérifié. |
| 1.3 (1) | Réduire 3 000 → 640 px divise les tailles par ≈ 4,7 : un défaut de 10 px n'en fait plus que 2, moins qu'une cellule de la grille la plus fine du détecteur (8 px) ; il devient invisible. |
| 1.3 (2) | Les photos PKU d'une carte sont la même prise de vue : le modèle « reconnaîtrait » l'image au lieu de détecter le défaut, et le score de test serait trop optimiste (fuite). |
| 2.4 | Un défaut raté part chez le client (panne, retour, risque) ; une fausse alarme coûte quelques secondes de vérification par un opérateur. |
| 4.1 (1) | Un défaut occupe souvent un seul petit patch : la moyenne le noierait parmi un millier de patchs normaux, le maximum le fait ressortir. |
| 4.1 (2) | Une banque plus petite représente moins bien la variabilité normale : quelques patchs normaux rares deviennent « loin » de la banque (fausses alarmes). Ici, P01 donne le même I-AUROC que P10 (0,963 contre 0,959 : l'écart est dans le bruit de mesure). |
| 4.5 (1) | La banque de pcb1 ne contient que des patchs de pcb1 : sur pcb3, **tous** les patchs seraient loin, le score serait énorme et la carte serait toujours « anormale ». C'est pourquoi on reconnaît le produit d'abord. |
| 4.5 (2) | Elle montre **où** la photo diffère des cartes normales apprises. Elle ne dit pas **quel** défaut c'est, ni s'il est grave : un reflet ou une poussière peuvent aussi chauffer la carte. |
| 4.5 (3) | Parce que les seuils et les résultats (AUROC 0,963, 7,5 % de fausses alarmes) ont été mesurés sur des photos **non redressées**. Redresser une photo de station changerait son score d'une façon qui n'a pas été mesurée sur des normales jamais vues ; on ne redresse donc que les photos qui, sinon, seraient mal jugées. La mesure sur la moitié B le confirme : redresser des photos de station fait passer les fausses alarmes de 7,5 % à 14,5 % (surtout pcb1). |
| 6.2 | Une petite tolérance réduit la bande « neutre » autour des pistes : les petits manques deviennent visibles, mais les petites erreurs d'alignement, le flou des bords et la sérigraphie dépassent aussi la bande. |
| 8.5 | Une erreur 422 : FastAPI valide les champs et signale que `image` est manquant. |
