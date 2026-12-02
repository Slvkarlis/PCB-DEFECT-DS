# Partie D — La plateforme « PCB Intelligence »

## Chapitre 16 — Pourquoi une plateforme, et l'état des lieux du 27 novembre

### D'un détecteur à un outil d'inspection

Fin novembre, le projet avait de bons modèles, mais ce n'était pas encore un **outil**. Un détecteur seul ne sait pas
quelle carte il regarde, ne garde pas l'historique, ne produit pas de rapport, et ne fait pas la différence entre une
carte nue et une carte assemblée. L'objectif est devenu :

1. inspecter une carte nue (le détecteur E013, **sans le modifier**) ;
2. reconnaître et compter les composants d'une carte assemblée, puis vérifier la **BOM** (la liste des pièces prévues) ;
3. reconnaître **quelle carte** on regarde (modèle et révision) ;
4. **expliquer** les résultats en séparant ce qui est vu de ce qui reste à vérifier ;
5. comparer, à terme, le **plan de fabrication** (Gerber) à la carte réelle ;
6. produire des **rapports PDF**, des exports **CSV**, un **historique** et un **tableau de bord**.

Principe directeur : **ambitieux mais démontrable**. Chaque module doit dire clairement quand il ne sait pas, au lieu
d'inventer un résultat.

### L'audit du départ : ce qui n'allait pas

Avant de construire, on a fait l'inventaire (comme pour les données en partie 1). Les problèmes trouvés :

| # | Problème | Traitement |
|---|---|---|
| A1 | Le dossier de code `src/pcbdet/data/` n'avait **jamais été enregistré dans git** (une règle `.gitignore` trop large l'excluait). Une copie neuve du projet ne pouvait même pas lancer la démo. | Règle corrigée. Le code original complet a été **retrouvé** dans une archive Google Drive du 9 novembre et restauré (D-P15), avec vérification que tout redonne exactement les mêmes résultats. |
| A2 | Aucun modèle de la partie 2 sur le nouveau PC. | Module « anomalies » réentraîné plus tard sur Colab. |
| A3 | Nouveau PC sans carte graphique, 2 cœurs, 10 Go. | Tout l'entraînement sur Colab ; la plateforme tourne sur processeur, **sans PyTorch** (D-P11). |
| A4 | Le code chargeait PyTorch même quand ce n'était pas nécessaire. | Chargement seulement si besoin ; tri des boîtes refait en numpy. |
| A5 | L'échelle automatique varie de 0,24 à 1,06 sur des photos dont le bon facteur est 0,5. | Documenté ; l'interface propose le facteur connu de la station. |

### La vérification de parité

Quand on reconstruit ou restaure du code, il faut prouver qu'il fait **exactement** la même chose. Test : 8 photos PKU,
2 échelles, 16 cas. Résultat : mêmes nombres de détections, mêmes scores (écart 0,0000), boîtes à 0,3 pixel près.

### Travailler avec Google Colab

Comme le PC ne peut pas entraîner, chaque nouveau modèle suit ce trajet :

>> Carnet Colab préparé sur le PC | Exécution sur un GPU de Colab | Résultats téléchargés (zip) | Installation dans models/ | Contrôle de parité sur le PC

Le **quota gratuit** de Colab est limité. Le 27 novembre au soir, il a été épuisé : deux entraînements prêts (EfficientAD
et C03) n'ont pas pu tourner. Le 28, le GPU était toujours refusé ; on a alors utilisé Colab **sans GPU** (processeur
seul), ce qui suffit pour télécharger et préparer des données. Le 2 décembre, les deux entraînements ont finalement
tourné sur **Kaggle** (un autre service gratuit avec GPU), avec les mêmes carnets adaptés.

:::retenir
- La plateforme est une **couche autour** des modèles : E013 n'est ni réentraîné ni modifié (D-P01).
- L'audit a trouvé du code jamais enregistré dans git : il a été restauré et vérifié.
- Le PC n'a pas de GPU : entraînement sur Colab, utilisation sur le processeur (ONNX).
:::

## Chapitre 17 — Le trajet d'une photo dans la plateforme

:::image
La plateforme fonctionne comme un **guichet de contrôle technique**. On dépose la voiture (la photo). Un employé
regarde d'abord de quel modèle il s'agit (identification), puis l'envoie vers les bons ateliers (routage). Chaque
atelier fait son contrôle et rend sa fiche. À la fin, le guichet rend un verdict global et range le dossier.
:::

>> Photo déposée | Identification de la carte | Routage : nue ou assemblée | Modules d'inspection | Verdict global | Rapport, historique, assistant

### Les étapes

1. **La photo est enregistrée** dans le dossier de l'inspection.
2. **Identification** : si la carte est dans la bibliothèque, on la reconnaît, et on récupère sa BOM et son type.
3. **Routage** (D-P04) : carte **nue** → détecteur de défauts ; carte **assemblée** → détecteur de composants, BOM,
   anomalies, marquages. En mode « automatique », le détecteur de composants décide (3 composants sûrs ou plus →
   assemblée). C'est indispensable : E013 n'a appris que des cartes nues, sa réponse sur une carte assemblée n'aurait aucun sens.
4. **Verdict global** = le **plus grave** des verdicts des modules.
5. Le résultat complet est rangé dans une petite base de données ; la page web, le PDF, le CSV et l'assistant le relisent.

### Les trois verdicts

| Verdict | Quand |
|---|---|
| **NON CONFORME** | au moins un défaut critique ou majeur |
| **À VÉRIFIER** | des défauts mineurs, une anomalie, un écart de BOM, un écart au plan… : un humain doit regarder |
| **CONFORME** | rien n'a été trouvé |

:::attention
« CONFORME » veut dire « **aucun défaut trouvé** », pas « carte garantie ». La plateforme l'écrit en toutes lettres.
:::

### Les briques techniques (sans entrer dans le code)

| Brique | Rôle | Pourquoi ce choix (D-P05) |
|---|---|---|
| **FastAPI** (`app/server.py`) | le serveur : reçoit les photos, lance l'analyse, rend les résultats | simple, documentation automatique (`/docs`), gère l'envoi de fichiers |
| **Page HTML/JavaScript** (`app/static/index.html`) | l'interface dans le navigateur | aucun outil de construction à installer sur un PC faible |
| **SQLite** (`var/platform.db`) | la base de données de l'historique | un seul fichier, aucun serveur à gérer |
| **Modules** (`src/pcbdet/service/`) | un fichier par fonction : défauts, identification, composants, BOM, anomalies, OCR, Gerber, assistant, rapport | chaque module est indépendant et testé à part |

La plateforme tourne sur le PC, à l'adresse `http://127.0.0.1:8000`. Rien n'est envoyé sur Internet (sauf l'assistant
Claude si on l'active explicitement, chapitre 23).

![L'interface : verdict, défauts numérotés, boutons Rapport PDF et Export CSV.](reports/platform/guide/screenshot_resultat_carte_nue.jpg)

:::retenir
- Trajet : photo → identification → routage → modules → verdict → rapport.
- Le routage évite d'utiliser un modèle sur des images qu'il n'a jamais apprises.
- Verdict global = le plus grave. CONFORME = rien trouvé, pas « garanti ».
:::

## Chapitre 18 — Module 1 : les défauts des cartes nues

C'est le cœur hérité de la partie 1 : **E013 tel quel**, mêmes tuiles, même fusion, mêmes seuils. Les chiffres de la
partie 1 restent donc valables. La plateforme ajoute trois choses.

### La gravité

Chaque défaut reçoit une **gravité**, selon une règle métier écrite à la main (D-P08), pas apprise :

| Gravité | Défauts | Pourquoi |
|---|---|---|
| **Critique** | piste coupée, court-circuit, trou manquant | coupe ou relie un conducteur : la carte ne marche pas |
| **Majeur** | morsure, éperon, cuivre en trop, trou d'épingle, trou décentré | réduit un conducteur ou un trou : risque de panne |
| **Mineur** | rayure, corps étrangers | cosmétique ou à nettoyer |

Il n'existe aucune donnée pour **apprendre** la gravité ; une règle lisible a l'avantage d'être vérifiable et modifiable.

### « À confirmer »

Un défaut détecté avec une confiance inférieure à 0,5 est marqué « à confirmer », mais **garde sa gravité** : le
verdict ne cache jamais un défaut critique possible.

### Le mode haut rappel

Option « Sensibilité : haut rappel » (D-P21) : on garde **toutes** les détections du modèle, même très peu sûres
(score ≥ 0,01). Les détections en plus s'affichent en pointillés, restent « à confirmer », et ne peuvent donner au pire
que « À VÉRIFIER ». Mesuré : le rappel maximal atteignable par classe en validation va de 84 % (rayure) à 100 % (trous).
**Non mesuré** : la précision de ces détections en plus. Sur l'unique photo de démonstration, les 2 détections
supplémentaires étaient fausses.

:::retenir
- Défauts = E013 inchangé + gravité (règle écrite) + verdict.
- Un défaut peu sûr garde sa gravité : on préfère vérifier que rater.
- Haut rappel : plus de détections, mais leur précision n'est pas mesurée.
:::

## Chapitre 19 — Module 2 : reconnaître la carte (identification)

:::image
Pour reconnaître une ville vue d'avion, vous ne comparez pas chaque pixel : vous repérez quelques **points
remarquables** (un pont, un clocher, un carrefour) et vous vérifiez qu'ils sont **placés les uns par rapport aux autres**
comme sur votre carte. Même si la photo est tournée ou prise de plus haut, la disposition reste la même.
:::

### La méthode : ORB + RANSAC

1. **ORB** repère des centaines de **points remarquables** sur la photo (coins, bouts de pistes, bords de composants)
   et décrit chacun par une petite signature.
2. On **apparie** ces points avec ceux de chaque carte de référence de la bibliothèque.
3. **RANSAC** ne garde que les appariements **cohérents entre eux** : ceux qui correspondent tous à un même déplacement
   de la carte (rotation, zoom, décalage). Les appariements dus au hasard sont éliminés.
4. Règle : la carte est **identifiée** si au moins **40** correspondances cohérentes, et au moins **1,5 fois** plus que la
   deuxième carte. Sinon : « inconnue », avec la liste des candidats.

Pourquoi pas un réseau de neurones (D-P06) ? Une seule photo de référence par carte suffit, pas besoin de PyTorch, et la
méthode distingue des **révisions** qui ne diffèrent que par quelques pistes.

### Le résultat

Bibliothèque de 4 cartes PKU ; requêtes : d'autres photos de ces cartes et de 2 cartes absentes, chacune en 6 versions
(originale, tournée de 8° et réduite, tournée de 180°, très réduite, recadrée, sombre et floue).

| Requêtes | Résultat |
|---|---|
| 24 photos de cartes connues | **24 / 24 identifiées** (au moins 678 correspondances) |
| 24 photos de cartes inconnues | **24 / 24 rejetées** (au plus 11 correspondances) |
| Mauvaise carte proposée | **0** |
| Temps | environ 1 s par photo |

Limite : sur PKU, les photos d'une carte sont la même prise de vue ; une vraie deuxième photo (autre éclairage, autre
appareil) reste à tester.

:::retenir
- Identification par points remarquables (ORB) et vérification géométrique (RANSAC).
- 24 / 24 connues identifiées, 24 / 24 inconnues rejetées, 0 erreur.
- Bonus important : RANSAC donne aussi **comment** la photo est tournée et zoomée par rapport à la référence. C'est ce qui servira au redressement (partie E).
:::

## Chapitre 20 — Module 3 : les composants et la BOM

### Le détecteur de composants

Un **nouveau** modèle, séparé de E013 (D-P03) : mélanger défauts et composants dans un seul réseau aurait dégradé le
détecteur de défauts.

- **Données** : RF100 « printed-circuit-board », 672 images (548 pour apprendre, 44 de validation, 80 de test).
  Environ 132 000 composants annotés, souvent **minuscules** : **8 pixels de côté en médiane**. Annotations incomplètes.
- **Choix des classes** : « Resistor Jumper » et « Capacitor Jumper » fusionnées avec « Resistor » et « Capacitor »
  (mêmes petits composants, étiquetés différemment selon les annotateurs, D-P09). 19 classes au final.
- **Expériences** : C01 (images de 640 px) contre C02 (1 280 px) sur Colab, puis sur Kaggle C04 (C02 avec un modèle
  plus gros, YOLO11m) et C03 (21 classes d'origine). Choix **sur la validation**, avec la mesure qui compte pour la BOM :
  l'**erreur de comptage**. Règle fixée d'avance : remplacer C02 seulement si l'erreur en validation est plus petite.

| Expérience | mAP50 test | Erreur de comptage (test) |
|---|---|---|
| C01, 640 px | 0,370 | 58,2 % |
| C02, 1 280 px | 0,447 | 56,0 % |
| C03, 21 classes d'origine | 0,399 | 51,5 % |
| **C04, YOLO11m, 1 280 px** (retenu) | **0,511** | **54,3 %** |

En validation (la seule qui décide) : C04 50,6 %, C02 53,2 %, C03 54,5 %. C03 fait un peu mieux que C04 **au test**,
mais choisir sur le test serait tricher : il n'est lu qu'une fois, à la fin.

Encore une fois, **plus de résolution aide** (+7,7 points), ce qui colle avec des composants de 8 pixels. Un modèle
plus gros aide aussi (+6,4 points), mais il coûte du temps : sur le PC, une photo passe de 2,2 s à 6,7 s.

![À gauche les composants annotés, à droite les détections de la plateforme (sur le processeur).](reports/platform/components_example_test.jpg)

:::attention
Une erreur de comptage de 54 % veut dire que **le comptage n'est pas fiable composant par composant**. Les gros
composants sont bien reconnus (condensateurs électrolytiques : 14 % d'erreur), les petits et les rares très mal
(réseaux de résistances : 72 trouvés pour 593 annotés). Comme les annotations RF100 sont incomplètes, la mesure est
pessimiste, mais le message reste clair.
:::

Contrôle sur le PC : erreur de comptage 54,8 % contre 54,3 % sur Kaggle, donc l'intégration est fidèle. Temps : **6,7 s par photo**.

### La vérification de BOM

La **BOM** (*Bill Of Materials*) est la liste des pièces prévues : par exemple « 16 résistances, 23 condensateurs,
11 circuits intégrés ». La plateforme :
1. lit la BOM (fichier CSV, en-têtes en français ou en anglais, plages comme « R5-R7 » développées) ;
2. compare, **type par type**, le nombre attendu au nombre compté ;
3. donne un statut : OK, manquant, en trop, non vérifiable.

Un écart donne « À VÉRIFIER », **jamais** une preuve : un composant peut être caché, mal éclairé ou jamais appris. Les
**valeurs** (10 kΩ ou 1 kΩ ?), les **références exactes** et la **polarité** sont listées comme « non vérifiables sur image ».

Un bogue trouvé pendant les tests de bout en bout : la BOM ne comptait que les détections au-dessus de 0,5, alors que le
seuil choisi sur la validation est 0,2. Résultat : 0 résistance comptée au lieu de 29 sur une image. Corrigé (D-P17).

:::retenir
- Détecteur de composants C04 : mAP50 0,511, erreur de comptage ≈ 54 % : **indicatif**.
- La BOM compare des **nombres par type**, pas les valeurs ni la polarité.
- Un écart de BOM = « à vérifier », pas « défectueux ».
:::

## Chapitre 21 — Module 4 : les anomalies des cartes assemblées

C'est PatchCore (chapitre 14), réentraîné sur Colab (carnet NB11) puis installé sur le PC.

### Les choix

- **Méthodes comparées** sur la moitié B de VisA (seuil choisi sur la moitié A, pour environ 5 % de fausses alarmes) :

| Méthode | pcb1 | pcb2 | pcb3 | pcb4 | Moyenne | Anomalies trouvées | Fausses alarmes |
|---|---|---|---|---|---|---|---|
| PatchCore 10 % | 0,961 | 0,927 | 0,955 | 0,995 | 0,959 | 85 % | 8,5 % |
| **PatchCore 1 % (installé)** | **0,968** | **0,931** | **0,960** | **0,995** | **0,963** | **83 %** | **7,5 %** |
| PaDiM (autre méthode) | 0,843 | 0,865 | 0,849 | 0,991 | 0,887 | 57 % | 6 % |
| EfficientAD (Kaggle) | 0,936 | 0,963 | 0,955 | 0,976 | 0,958 | 80 % | 5 % |

- **EfficientAD** n'est pas installé : il fait mieux sur pcb2 mais moins bien en moyenne (0,958 contre 0,963). Il a
  appris 8 000 pas au lieu des 70 000 de l'article (temps de GPU limité) : il pourrait faire mieux avec plus de temps.
- **Pourquoi 1 % et pas 10 %** (D-P20) : même qualité (0,963 contre 0,959), mais une banque **10 fois plus petite**
  (19 Mo par produit), donc rapide sur un processeur à 2 cœurs.
- **Sans PyTorch** : le réseau est en ONNX, les banques en fichiers numpy. Contrôle de parité : écart maximal de
  **0,01 %** entre Colab (GPU) et le PC (processeur).
- **Reconnaissance du produit** : avant tout verdict, on vérifie de quel produit il s'agit (distance médiane des patchs à
  chaque banque). Produit inconnu → **pas de verdict d'anomalie** (« non évalué »), plutôt qu'un faux résultat.

### Un essai de bout en bout

Photo de pcb3 avec des broches tordues : produit pcb3 reconnu, score **1,67** pour un seuil de **1,04**, zone A1 sur les
broches, verdict « À VÉRIFIER », 6,1 s au total.

![Carte pcb3 : la carte de chaleur et la zone A1 tombent sur les broches tordues.](reports/platform/guide/annotee_pcba_anomalie.jpg)

À l'inverse, sur la photo de démonstration pcb1, le score est 1,03 pour un seuil de 1,10 : **anomalie manquée**. C'est
cohérent avec le rappel mesuré sur pcb1 (69 % seulement). Le cours le montre exprès : un bon outil a des ratés, et il
faut les connaître.

:::retenir
- PatchCore 1 % : AUROC 0,963, 83 % des anomalies trouvées, 7,5 % de fausses alarmes (moitié B).
- Il tourne sur le PC sans PyTorch, à 0,01 % près des résultats de Colab.
- Il reconnaît le produit d'abord ; sinon il ne juge pas.
- 4 produits seulement (pcb1 à pcb4) : un nouveau produit demande ses propres photos normales et un passage sur Colab.
:::

## Chapitre 22 — Modules expérimentaux : le plan Gerber et la lecture des marquages

Ces deux modules sont marqués **expérimentaux** dans l'interface : ils n'ont été validés que sur des données
**synthétiques** (fabriquées par nos scripts), faute de données réelles libres (D-P24).

### Comparer la carte au plan Gerber

Le **Gerber** est le fichier du plan de fabrication du cuivre. L'idée : superposer la photo de la carte nue au plan, et
signaler ce qui manque ou ce qui est en trop.

>> Lire le Gerber (lecteur écrit pour le projet) | Trouver le cuivre sur la photo | Superposer photo et plan (ECC) | Différence avec tolérance 0,10 mm | Zones G1, G2…

Résultats sur 30 cartes synthétiques (une sur deux « difficile » : sérigraphie blanche, flou, bruit, photo tournée) :
- coupures et îlots de cuivre de 0,25 mm et plus : trouvés à **91–100 %** ;
- très petits défauts (morsures, éperons de 0,12–0,2 mm) : **0–7 %** ;
- 0 fausse alarme sur les cartes propres, **2,4 par carte** avec sérigraphie (l'encre blanche est prise pour du cuivre) ;
- superposition correcte sur les 30 cartes, même tournées.

![Carte synthétique : défauts du détecteur (numéros) et écarts au plan (G1 à G6).](reports/platform/guide/annotee_carte_nue_gerber.jpg)

### Lire les marquages des puces (OCR)

L'**OCR** (*reconnaissance optique de caractères*) lit le texte imprimé sur les circuits intégrés (par exemple « LM358 »).
Modèles prêts à l'emploi du « zoo » OpenCV (D-P23), rien à installer. Les puces sont trouvées par le détecteur de
composants, puis lues dans 4 orientations ; on garde la plus sûre.

| 60 puces synthétiques | Caractères justes |
|---|---|
| cas simples | 78 % |
| cas difficiles (encre grise, reflet, flou, petite taille) | 38 % |

Sur une vraie photo : « 3362 » lu juste, mais « 309H » au lieu de « LM393 ». Si la puce fait moins de 40 pixels, la
plateforme écrit « trop petit » au lieu d'inventer une référence.

![Puces synthétiques utilisées pour tester l'OCR.](reports/platform/guide/ocr_puces_synthetiques.jpg)

:::retenir
- Gerber : trouve les gros écarts, rate les très petits, la sérigraphie gêne. Jamais testé sur une vraie carte avec son Gerber.
- OCR : correct sur des marquages gros et nets, souvent faux sur de vraies puces.
- « Synthétique » sert à trouver les bogues et les limites, pas à promettre une performance réelle.
:::

## Chapitre 23 — Module 5 : l'assistant

L'assistant répond aux questions sur une inspection (« pourquoi c'est non conforme ? », « où est le défaut 3 ? »).

### Une règle : trois parties, toujours

Chaque réponse est découpée en (D-P07) :
1. **Observé par les modèles** : ce que les détecteurs ont réellement vu ;
2. **Interprétation** : ce que cela signifie habituellement (connaissance générale) ;
3. **À vérifier** : le contrôle électrique ou visuel à faire par un humain.

Les détecteurs sont la **source de vérité** : l'assistant ne doit pas inventer des défauts qu'ils n'ont pas vus.

### Deux « cerveaux » possibles

- **Local** (par défaut) : des règles écrites, sans modèle de langage. Il ne « voit » rien d'autre que les sorties des
  détecteurs. Rien ne sort du PC.
- **Claude vision** (optionnel, **désactivé par défaut**, D-P16) : reçoit le même résumé **plus la photo**, et doit
  garder les trois parties. Il ne s'active qu'avec un réglage explicite et une clé. Raison : la photo d'une carte peut
  être confidentielle. En cas d'erreur (réseau, quota), la réponse locale prend le relais.

:::retenir
- Observé / interprétation / à vérifier : toujours séparés.
- Par défaut, tout reste sur le PC ; Claude n'est utilisé que si on le choisit.
:::

## Chapitre 24 — Historique, rapports et tests

### Ce que la plateforme garde et produit

- **Historique** : chaque inspection est enregistrée (date, carte, verdict, défauts par gravité, composants, BOM, temps).
- **Tableau de bord** : verdicts, taux de non-conformité, défauts par type et par jour, résultats par carte.
- **Rapport PDF** par inspection, **export CSV** d'une inspection ou de tout l'historique, image annotée.
- **Bibliothèque de cartes** (onglet « Cartes ») : photo de référence, nom, révision, type, BOM.

### Les tests automatiques

**28 tests** vérifient le code à chaque modification (`pytest`) : tuilage, fusion, métriques, BOM, verdict,
identification, l'API de bout en bout (envoi d'une photo, PDF, CSV, assistant), Gerber, OCR, haut rappel, anomalies et
redressement. Un test est un petit programme qui vérifie automatiquement qu'un résultat connu est toujours obtenu.

### Les échantillons pour vérifier soi-même

Le dossier `samples/` contient **un fichier par module**, avec le résultat attendu, **mesuré en faisant passer le fichier
dans la vraie plateforme** (`samples/LISEZMOI.md`) :

| # | Fichier | Résultat attendu |
|---|---|---|
| 1 | carte nue DeepPCB | NON CONFORME, exactement les 10 défauts annotés |
| 2 | carte nue + son Gerber (synthétique) | 6 écarts au plan = les 6 défauts injectés |
| 3 | pcb3, broches tordues | À VÉRIFIER, zone A1 sur les broches |
| 4 | pcb4 anormale | À VÉRIFIER, 2 zones |
| 5 | pcb2 normale | CONFORME |
| 6 | carte RF100 + BOM | environ 77 composants, écarts de comptage |
| 7 | pcb3 tournée de 12° | identifiée et redressée (partie E) |

:::attention
Les échantillons sont des **démonstrations**, pas des mesures. Par exemple, la photo DeepPCB a peut-être servi à
l'entraînement, et la photo pcb2 « normale » est l'image de référence du produit. Les vraies mesures sont celles des
chapitres précédents, faites sur des images jamais vues.
:::

:::question
1. Pourquoi faut-il router la photo (nue ou assemblée) avant de lancer un détecteur ?
2. Pourquoi la gravité est-elle une règle écrite plutôt qu'un modèle appris ?
3. Que donne ORB + RANSAC en plus du nom de la carte ?
4. Pourquoi un écart de BOM ne rend-il jamais une carte « NON CONFORME » ?
5. Pourquoi le module d'anomalies refuse-t-il de juger une carte dont il ne reconnaît pas le produit ?
:::
