# PCB Intelligence — document vivant de la plateforme

> Ce document suit l'évolution du projet : vision, état réel, architecture, décisions, résultats mesurés, limites et feuille de route.
> **Il est mis à jour à chaque décision ou avancée importante.** Dernière mise à jour : **2026-11-27, soir** (branche `platform`).
>
> Légende des statuts : ✅ implémenté et testé · 🧪 expérimental · 🟡 code prêt, modèle à entraîner · ⏳ planifié.
> Aucun chiffre de ce document n'est estimé ou inventé : chaque résultat renvoie au script et au fichier qui l'ont produit.

---

## 1. Vision et objectifs

Passer d'un **détecteur de défauts de PCB** à une **plateforme d'analyse de cartes électroniques** qui :

1. inspecte une carte nue (défauts du cuivre) — le cœur existant, conservé tel quel ;
2. reconnaît et compte les composants d'une carte assemblée, puis vérifie la **BOM** ;
3. identifie le **modèle et la révision** de la carte ;
4. **explique** les résultats (assistant) en séparant ce qui est observé de ce qui reste à vérifier électriquement ;
5. compare, à terme, le **plan (Gerber)** à la carte réelle ;
6. produit des **rapports PDF**, des **exports CSV**, un **historique** et un **tableau de bord qualité**.

Principe directeur : **ambitieux mais démontrable**. Chaque module est une couche autour d'un modèle figé ou d'un algorithme déterministe ; il dit clairement quand il n'est pas disponible au lieu d'inventer un résultat.

---

## 2. Audit de l'existant (phase 1, 2026-11-27)

### 2.1 Ce qui existait
| Élément | État |
|---|---|
| Partie 1 — détecteur de défauts de cartes nues | **E013** (YOLO26s, tuiles 640 px, toutes les cartes saines), ONNX CPU dans `models/final/`. Test sur cartes jamais vues : 85 % des défauts trouvés avec une bonne boîte, 0,29 fausse alarme par image (`reports/rapport_partie1.md`). |
| Partie 2 — cartes assemblées (VisA) | PatchCore + YOLO11s-seg + comparaison à une référence ; fusion I-AUROC 0,997 (`reports/rapport_partie2.md`). |
| Code | Paquet `pcbdet` (src/), scripts numérotés, 4 fichiers de tests, cours en français, notebooks Colab NB00–NB07. |
| Interface | Une petite webapp autonome (`http.server`) existait dans une copie locale, hors git. |

### 2.2 Problèmes trouvés à l'audit
| # | Problème | Gravité | Traitement |
|---|---|---|---|
| A1 | **Le sous-paquet `src/pcbdet/data/` n'a jamais été versionné** : la règle `data/` du `.gitignore` l'excluait aussi. Un clone neuf ne pouvait même pas lancer `scripts/demo.py` (import de `pcbdet.data.tiling`). | bloquant | Règle corrigée en `/data/`. D'abord `tiling.py` et `scale.py` reconstruits ; puis **le paquet original complet (15 fichiers) a été retrouvé** dans `pcb_code.zip` (archive Colab du 9 nov.) et restauré (D-P15). Parité vérifiée (§ 9.1). |
| A2 | Seul le modèle final P1 est sur cette machine : **aucun poids de la partie 2** (PatchCore, YOLO-seg), aucun jeu de données. | fort | Le module « anomalies PCBA » est affiché « indisponible » ; réentraînement prévu sur Colab (feuille de route). |
| A3 | Machine actuelle : **Ryzen 3 3200U, 2 cœurs, 10 Go de RAM, sans GPU NVIDIA**, Python 3.14 seulement. Le projet a été entraîné sur un Ryzen 7 2700 + RTX 4060 Ti. | fort | Tout l'entraînement passe par Colab ; la plateforme tourne en CPU pur, sans PyTorch (D-P11). Inférence ≈ 4× plus lente qu'annoncé dans le rapport (§ 9.3). |
| A4 | `OnnxBackend` importait PyTorch même quand le modèle n'en a pas besoin. | moyen | Import paresseux + NMS en numpy, résultats identiques (D-P11). |
| A5 | L'échelle « auto » (largeur des pistes) varie de 0,24 à 1,06 sur des photos PKU dont le bon facteur est 0,5. | moyen (connu) | Documenté ; l'interface propose le facteur connu de la station (×0,5 pour PKU). |

### 2.3 Évaluation de l'architecture existante
* **Points forts** : pipeline d'inférence propre et testé (tuiles, fusion corrigée D016, seuils par classe), export ONNX à parité, méthodologie rigoureuse (découpages par carte, choix sur la validation, tests séparés).
* **Points faibles** : pas d'interface ni d'API, pas de persistance des inspections, code de données non versionné, dépendance implicite au GPU/PyTorch, pas de séparation « modèle » / « service ».

---

## 3. Priorisation des fonctionnalités (phase 2)

Notes de 1 (faible) à 5 (fort). « Compatibilité » = réutilisation de l'existant.

| Fonction | Difficulté | Données disponibles | Impact | Temps | Compatibilité | Décision |
|---|---|---|---|---|---|---|
| Plateforme (API, interface, historique, PDF, CSV, tableau de bord) | 2 | aucune nécessaire | 5 | 1–2 j | 5 | **P1** ✅ |
| E. Identification de carte | 2 | 1 photo de référence par modèle | 4 | 1 j | 5 (recalage ORB existant) | **P1** ✅ |
| A. Détection de composants | 3 | RF100 (672 images, CC BY 4.0, annotations incomplètes) ; FICS-PCB (inscription) | 5 | 1 j + Colab | 4 (nouveau modèle séparé) | **P2** ✅ (modeste, § 9.7) |
| B. Vérification BOM | 2 (logique) | dépend de A | 5 | 1 j | 5 | **P2** ✅ logique, dépend de A |
| C. Assistant | 3 | contexte des modèles | 4 | 1–2 j | 4 | **P3** ✅ local, VLM ⏳ (choix du fournisseur) |
| F. Défauts avancés : gravité | 1 | — | 4 | 0,5 j | 5 | **P1** ✅ |
| F. Haut rappel petits défauts (RT-DETR E009, tuiles plus fines) | 3 | jeux P1 (à retélécharger) | 3 | Colab | 4 | **P4** ⏳ |
| F. PaDiM / EfficientAD vs PatchCore | 3 | VisA (à retélécharger) | 3 | Colab | 4 | **P4** ⏳ |
| OCR des marquages | 4 | ICText sous NDA ; pas de jeu libre trouvé | 3 | 2–3 j | 3 | **P5** ⏳ (D-P13) |
| D. Plan Gerber vs carte réelle | 5 | aucune paire publique Gerber + photo connue | 3 | 3–5 j | 3 (recalage existant) | **P6** 🧪 ⏳ |

---

## 4. Architecture (phase 3)

```
                      ┌────────────────────────── app/static/index.html ──────────────────────────┐
                      │ Inspection · Historique · Tableau de bord · Cartes · Modules (HTML/JS, sans build) │
                      └───────────────────────────────────┬───────────────────────────────────────┘
                                                          │ HTTP / JSON
                      ┌──────────────── app/server.py (FastAPI, un processus, CPU) ────────────────┐
                      │ /api/analyze · /api/inspections/* · /api/stats · /api/boards · /report.pdf  │
                      └───────────────────────────────────┬───────────────────────────────────────┘
                                                          │
                     src/pcbdet/service/pipeline.py  (Platform : routage + verdict global)
        ┌──────────────┬───────────────┬──────────────┼───────────────┬──────────────┬──────────────┐
   identify.py     defects.py      components.py     bom.py        assistant.py    report.py / render.py
   ORB + RANSAC    E013 inchangé   YOLO ONNX         BOM ↔ comptage contexte fondé   PDF, CSV, image annotée
   (bibliothèque)  tuiles + seuils (Colab NB10)                     + fournisseur
        │               │                                                                  │
   var/boards/     src/pcbdet/infer (tiled, merge, backends, autoscale)          storage.py : SQLite
                   src/pcbdet/data/tiling.py (reconstruit)                        var/platform.db + var/inspections/
```

### 4.1 Déroulement d'une inspection
1. La photo est enregistrée (`var/inspections/<id>/original.*`).
2. **Identification** (si la bibliothèque n'est pas vide) : si la carte est reconnue, sa BOM et son type (nue / assemblée) sont repris automatiquement.
3. **Routage** : « nue » → détecteur de défauts ; « assemblée » → détecteur de composants (+ BOM) ; « auto » → le détecteur de composants décide (≥ 3 composants confiants → assemblée). Sans détecteur de composants, « auto » suppose une carte nue et le dit.
4. **Verdict global** = le plus sévère entre le verdict des défauts et celui de la BOM.
5. Le résultat complet (JSON) est stocké dans SQLite ; l'interface, le PDF, le CSV et l'assistant le relisent.

### 4.2 Base de données
Une table `inspections` : colonnes de synthèse (date, fichier, type, carte, verdict, nombres de défauts par gravité, composants, statut BOM, temps) + le résultat JSON complet. Les statistiques du tableau de bord sont calculées dessus. Passer à PostgreSQL ne changerait que `storage.py`.

### 4.3 API
Voir l'en-tête de `app/server.py` (liste complète). Documentation interactive automatique : `http://127.0.0.1:8000/docs`.

---

## 5. Les fonctionnalités en détail

### F — Défauts de carte nue (cœur) ✅
* **Modèle** : E013 inchangé (YOLO26s, ONNX), mêmes tuiles 640 px / 20 %, même fusion (IoS + NMM, `min_ratio` 0,8), mêmes seuils par classe. Les chiffres du rapport partie 1 restent donc valables.
* **Ajouts** : gravité, « à confirmer », verdict, position, taille.
* **Gravité** (`service/severity.py`, règle métier explicite, **pas** une mesure) : *critique* = coupe ou relie un conducteur (piste coupée, court-circuit, trou manquant) ; *majeur* = réduit un conducteur ou un trou (morsure, éperon, cuivre en trop, trou d'épingle, trou décentré) ; *mineur* = cosmétique ou à nettoyer (rayure, corps étrangers). Une détection de confiance < 0,5 est marquée « à confirmer » mais **garde sa gravité** : le verdict ne cache jamais un défaut critique possible.
* **Verdict** : NON CONFORME (≥ 1 critique ou majeur) · À VÉRIFIER (mineurs seulement) · CONFORME (rien trouvé) — avec l'avertissement « conforme = aucun défaut trouvé, pas carte garantie ».
* **Mode haut rappel** (D-P21) : option « Sensibilité » (`sensitivity=high`). Toutes les détections du modèle (score ≥ 0,01) sont gardées ; celles sous le seuil standard sont marquées « haut rappel » (pointillés), toujours « à confirmer », et ne peuvent donner au plus que « À VÉRIFIER ». Mesuré : rappel maximal de validation par classe (84 % rayure … 100 % trous). **Non mesuré** : la précision de ces détections supplémentaires (§ 9.9).

### E — Identification de carte ✅
* **Méthode** : points ORB de la photo appariés à ceux de chaque carte de référence, puis vérification géométrique RANSAC (même principe que `reference/registration.py`). Même dessin de carte → des centaines de correspondances cohérentes ; autre dessin → une dizaine au plus.
* **Règle** : identifiée si ≥ 40 correspondances et ≥ 1,5× la deuxième carte ; sinon « inconnue » avec les candidats.
* **Bibliothèque** : onglet « Cartes » (photo de référence, nom, révision, type, BOM optionnelle). Une carte reconnue apporte sa BOM à l'inspection.

### A — Détection de composants ✅ (expérimental : comptage indicatif)
* **Données** : RF100 « printed-circuit-board » (Roboflow 100, miroir Hugging Face `Francesco/printed-circuit-board`, sommes SHA-256 vérifiées). Audit : § 9.5.
* **Modèle** : YOLO11m (C04) séparé du détecteur de défauts (D-P03), entraîné sur Kaggle (`kaggle/K01_composants.ipynb`), exporté en ONNX. Avant le 02/12 : YOLO11s C02 (Colab, `colab/NB10_composants.ipynb`).
* **Plan d'expériences** : C01 (640 px) / C02 (1280 px) sur Colab ; C04 (C02 avec YOLO11m) / C03 (1280 px, 21 classes d'origine) sur Kaggle le 02/12 (D-P26). Choix **sur la validation** par l'erreur de comptage (ce qui sert à la BOM) ; test lu une fois. **Retenu : C04** (§ 9.7).
* **Information sur chaque composant** : rôle habituel de chaque type (`components.CATALOG`) — connaissance générale, pas une sortie de modèle.
* **État** : modèle C04 intégré (`models/components/`), ONNX sur CPU, 6,7 s par photo sur ce PC (C02 : 2,2 s). Le comptage reste **approximatif** (erreur relative ≈ 54 % par type sur le test) : la BOM l'affiche à côté de chaque résultat.

### B — Vérification BOM ✅ (logique) / dépend de A
* **Entrée** : CSV (virgule, point-virgule ou tabulation) ; colonnes reconnues en français et en anglais (Designator/Référence, Quantity/Qté, Type, Comment/Valeur…). Plages « R5-R7 » développées. Type déduit du texte, sinon du préfixe du repère (R → résistance, C → condensateur, U → circuit intégré…).
* **Sortie** : par type, attendu / détecté / écart / statut (OK, manquant, en trop, non vérifiable) et un verdict CONFORME / ÉCARTS / NON VÉRIFIABLE.
* **Honnêteté** : un écart n'est pas une preuve (composant caché, mal éclairé ou non appris) ; les **valeurs**, les **références exactes** et la **polarité** sont listées comme « non vérifiables sur image ».

### C — Assistant ✅ (local) / Claude vision ✅ optionnel, désactivé par défaut
* **Architecture** : `build_context()` résume l'inspection (défauts avec gravité, confiance et zone ; composants ; BOM ; carte identifiée ; limites) → un **fournisseur** répond.
* **Réponse en trois parties**, toujours : *observé par les modèles* / *interprétation* (connaissance générale) / *à vérifier* (contrôle électrique ou visuel proposé).
* **Fournisseur actuel** : `LocalProvider`, à base de règles, sans modèle de langage (résumé, explication d'un défaut, localisation, composants, BOM, carte). Il ne « voit » rien d'autre que les sorties des détecteurs.
* **Claude (vision)** : `ClaudeProvider` (modèle `claude-opus-5-5`) reçoit le même contexte **plus la photo** (≤ 1568 px) ; un schéma JSON impose les trois parties ; le repli serveur `fallbacks` est activé. **Désactivé par défaut** : il ne s'active qu'avec `PCB_ASSISTANT=claude`, le paquet `anthropic` et des identifiants Anthropic (D-P16). Toute erreur (réseau, quota, refus) renvoie la réponse locale, signalée comme telle. Testé avec un faux client (pas d'appel réel : pas de clé sur ce PC).

### D — Plan (Gerber) vs carte réelle 🧪 (expérimental, validé sur cartes synthétiques seulement)
* **Lecture du Gerber** (`service/gerber.py`, écrit pour le projet, sans bibliothèque externe — D-P22) : RS-274X, ouvertures C/R/O/P, G01/G02/G03 (+ G75), flashs D03, régions G36/G37, polarité LPD/LPC, unités MM/IN. Non pris en charge (signalé) : macros d'ouverture (AM), step-and-repeat.
* **Cuivre sur la photo** : Otsu **à deux niveaux** (fond / substrat / cuivre) sur 3 canaux et 2 polarités ; le candidat qui s'aligne le mieux est gardé.
* **Recalage** : ECC + homographie, du grossier au fin, 4 rotations essayées ; initialisation par la boîte englobante du cuivre.
* **Différence** avec tolérance (0,10 mm par défaut) : *cuivre manquant* (coupure, morsure) et *cuivre en trop* (court-circuit, éperon), zones G1, G2… sur l'image, position en mm sur le plan.
* **Résultats** (§ 9.10) : sur 30 cartes synthétiques, écarts ≥ 0,25 mm trouvés à 91–100 %, petits écarts (0,12–0,2 mm) à 0–7 % ; 0 fausse alarme sur cartes propres, 2,4 avec sérigraphie. **Aucune donnée réelle** (Gerber + photo de la même carte) n'a pu être testée.
* Dans la plateforme : fichier Gerber optionnel à l'inspection, carte nue seulement ; un écart donne au plus « À VÉRIFIER ».

### G — Anomalies de cartes assemblées (PCBA) ✅ (4 produits VisA)
* **Méthode** : PatchCore (WideResNet50 couches 2+3, 256 px, banque mémoire = coreset **1 %**) — D-P20. Réseau en ONNX (`models/pcba/pcba_backbone.onnx`, la réduction de canaux 1536→1024 est remplacée par sa matrice exacte), une banque par produit (`models/pcba/pcbX/bank.npy`). Pas de PyTorch sur le poste.
* **Reconnaissance du produit** : distance médiane des patchs à chaque banque, comparée à une limite mesurée sur Colab (mi-chemin entre les cartes normales du produit et les photos des autres produits). Produit inconnu → pas de verdict d'anomalie.
* **Redressement sur la carte identifiée** (D-P25, 28/11) : PatchCore ne connaît que le cadrage de ses photos d'apprentissage. Si la photo est identifiée dans la bibliothèque, la transformation trouvée par l'identification (ORB + RANSAC) sert à redresser la photo dans le cadre de la référence **quand le cadrage diffère nettement** (rotation > 3°, taille de la carte dans le cadre > 10 % ou décalage du centre > 8 % du cadre ; l'angle est lu en pixels, l'échelle et le décalage relativement au cadre), ou quand aucun produit ne reconnaît la photo telle quelle. Zones et carte de chaleur sont reportées sur la photo d'origine. La photo de référence de la bibliothèque doit être cadrée comme les photos d'apprentissage. Résultats § 9.8.
* **Sortie** : score / seuil (seuil choisi sur la moitié A pour ≈ 5 % de fausses alarmes), carte de chaleur, zones A1, A2… ; verdict « À VÉRIFIER » si anomalie (méthode non supervisée : elle dit *où*, pas *quoi*).
* Comparaison PatchCore 10 % / 1 %, PaDiM et EfficientAD : § 9.8.

### H — Lecture des marquages (OCR) 🧪 (expérimental)
* **Modèles** : PP-OCRv3 (détection) + CRNN anglais (lecture), model zoo OpenCV (Apache-2.0), exécutés par OpenCV DNN (`service/ocr.py`, D-P23). Décodage CTC fait par nous pour obtenir une confiance.
* **Pipeline** : boîtes « circuit intégré » du détecteur de composants → recadrage → 4 orientations essayées, celle de plus grande confiance gardée. Boîtier < 40 px : « trop petit », pas de lecture.
* **Résultats** (§ 9.11) : puces synthétiques seulement (aucun jeu libre de marquages réels) — 78 % des caractères justes (cas simples), 38 % (cas difficiles). Sur les photos RF100 (640 px), les circuits intégrés sont trop petits pour être lus.

### Plateforme ✅
Interface (inspection, superposition des boîtes, tableau cliquable, assistant, BOM), historique, tableau de bord (verdicts, taux de non-conformité, défauts par type et par jour, composants, par carte), rapport PDF, export CSV par inspection et de tout l'historique.

---

## 6. Modèles, algorithmes et jeux de données

| Usage | Modèle / algorithme | Données | Licence | Où |
|---|---|---|---|---|
| Défauts carte nue | YOLO26s E013, tuiles 640 px, ONNX | DsPCBSD+, PKU, DeepPCB (test PCB-Defect) | CC BY 4.0 / sans licence explicite / MIT | `models/final/` |
| Composants | YOLO11m C04 (1280 px, 19 classes) | RF100 printed-circuit-board | carte HF « cc » ; RF100 diffusé en CC BY 4.0 (à confirmer sur la page Roboflow) | `models/components/` |
| Identification | ORB + RANSAC (OpenCV) | 1 photo de référence par carte | — | `var/boards/` |
| Assistant | règles + contexte (VLM à choisir) | — | — | `service/assistant.py` |
| Anomalies PCBA | PatchCore 1 % (WideResNet50, ONNX + banques numpy) | VisA pcb1–4 | CC BY 4.0 | `models/pcba/` |
| OCR marquages | PP-OCRv3 + CRNN EN (OpenCV DNN) | modèles pré-entraînés (OpenCV zoo) | Apache-2.0 | `models/ocr/` |
| Gerber | lecteur RS-274X + ECC (OpenCV) | — | — | `service/gerber.py` |

Autres jeux repérés (non utilisés à ce jour) : **FICS-PCB** (≈ 9 900 images de 31 cartes, ≈ 77 000 composants, téléchargement après inscription sur Trust-Hub) ; **FPIC** (successeur, segmentation, inscription) ; **ICText** (marquages de circuits intégrés, 10 000 images, accès sous NDA) ; petits jeux Roboflow Universe (licences variables).

---

## 7. Décisions techniques (journal)

| ID | Décision | Justification |
|---|---|---|
| D-P01 | La plateforme est une **couche autour** des modèles existants ; E013 n'est ni réentraîné ni modifié. | Garder valides les résultats publiés ; risque nul sur le cœur. |
| D-P02 | `pcbdet.data.tiling` et `.scale` **reconstruits** ; `.gitignore` corrigé (`/data/`). *Remplacée par D-P15.* | Le code n'avait jamais été versionné (A1). Reconstruit depuis les appelants, les tests et la copie autonome de la webapp ; parité exacte vérifiée (§ 9.1). |
| D-P03 | **Modèles séparés** pour défauts (carte nue) et composants (carte assemblée). | Domaines d'images différents ; un réseau unique ferait concourir les classes et dégraderait le détecteur de défauts. |
| D-P04 | **Routage** par type de carte avant toute détection. | E013 n'a appris que des cartes nues : sur une carte assemblée, sa sortie n'a pas de sens. |
| D-P05 | **FastAPI** + page **HTML/JS sans build** + **SQLite**. | FastAPI : validation, envoi de fichiers, documentation `/docs`, calcul dans un pool de threads. Pas de Node ni de build sur un PC faible. SQLite : un fichier, aucun serveur ; suffisant pour une station. |
| D-P06 | Identification par **ORB + RANSAC**, pas par plongement DINOv2. | Une seule photo par modèle suffit ; pas de PyTorch ; distingue des révisions qui ne diffèrent que par quelques pistes. Un plongement reste utile plus tard pour préfiltrer une très grande bibliothèque. |
| D-P07 | Assistant **fondé sur les sorties des modèles**, réponses en trois parties, fournisseur interchangeable. | Les détecteurs sont la source de vérité ; un VLM généraliste voit mal les micro-défauts et peut inventer. La séparation observé / à vérifier est exigée par le cahier des charges. |
| D-P08 | **Gravité = règle métier explicite**, distincte de la confiance. | Aucune donnée de gravité n'existe pour l'apprendre ; une règle lisible est vérifiable et modifiable. |
| D-P09 | Fusion « Resistor Jumper » → « Resistor », « Capacitor Jumper » → « Capacitor » (C01, C02) ; C03 garde les 21 classes pour mesurer l'effet. | Planche `reports/platform/components_ambiguous_classes.jpg` : mêmes petits CMS, étiquetés par d'autres annotateurs (surtout sur une famille de cartes bleues denses). Deux étiquettes pour un même objet gênent l'apprentissage et faussent la BOM. |
| D-P10 | Composants : photo **étirée** au format carré (comme RF100) ; résolution 640 vs 1280 testée. | Les images RF100 sont des cartes entières étirées à 640×640 ; composant médian = 8 px de côté → la résolution est la première variable à tester. |
| D-P11 | Chemin CPU **sans PyTorch** (NMS numpy si torch est absent). | Installation légère sur la machine de démonstration ; YOLO26 exporté inclut déjà sa NMS. |
| D-P12 | Environnement Python **3.14** sur cette machine (3.12 à l'origine). | Seul Python présent ; parité vérifiée, tests verts. |
| D-P13 | **OCR reporté.** | ICText (le jeu de référence) est sous NDA ; aucun jeu libre trouvé ; les marquages gravés au laser sont illisibles à la résolution d'une photo de carte entière. À reprendre sur des recadrages haute résolution des circuits intégrés, une fois le détecteur de composants entraîné, après un essai sur quelques images. |
| D-P14 | Gerber : **expérimental, en dernier.** | Pas de paires Gerber + photo publiques connues ; résultat incertain (voir § 5 D). |
| D-P15 | **Restauration de `src/pcbdet/data/` d'origine** depuis `pcb_code.zip` (Drive, 9 nov.) ; seuls ces fichiers sont repris, le reste du code garde la version git (plus récente : correctif de fusion du 11 nov., E013 du 12 nov.). | Code original plutôt qu'une reconstruction. Contrôles : les 94 imports `pcbdet.data` de tous les scripts (y compris ceux écrits après le 9 nov.) se résolvent ; 19 tests verts ; parité inchangée. Le `tiling.py` d'origine garde en plus les fragments coupés « encore grands » (≥ 24 px, ≥ 15 % visibles) : cela ne touche que la création des tuiles d'entraînement, pas l'inférence. Limite : si un fichier de données a été modifié après le 9 nov., cette modification n'est pas récupérable. |
| D-P16 | Assistant : **Claude vision optionnel, désactivé par défaut** (`PCB_ASSISTANT=claude`), repli automatique sur la réponse locale. | La photo d'une carte peut être confidentielle : rien ne quitte le PC sans un choix explicite. Le modèle reçoit le contexte des détecteurs (source de vérité) et doit garder les trois parties (schéma JSON). |
| D-P17 | La **BOM utilise le seuil de comptage choisi sur la validation** (0,20), le même que le module composants. | Un seuil fixe de 0,5 sous-comptait fortement les petits CMS (trouvé en test de bout en bout). |
| D-P18 | **C03 (21 classes) non exécuté** (exécuté le 02/12 sur Kaggle, voir D-P26) ; C02 retenu sur la validation. *Mise à jour 27/11 soir : notebook séparé `colab/NB10b_composants_C03.ipynb` prêt (C03 seul, comparé à la valeur C02 de validation 0,532) ; pas lancé : quota GPU épuisé par NB11.* | Sans Drive monté, une coupure de la session Colab aurait tout perdu ; C02 suffisait pour intégrer le module. La fusion reste justifiée par la planche d'exemples ; l'ablation est à refaire (R1). |
| D-P19 | Sur Colab, le jeu de composants est **reconstruit depuis Hugging Face** quand le zip n'est pas sur Drive, avec contrôle d'identité. | L'envoi de 126 Mo depuis le PC n'était pas nécessaire ; l'empreinte des étiquettes prouve que c'est le même jeu. |
| D-P20 | Anomalies PCBA : **PatchCore 1 %** déployé (pas 10 %) ; réseau en ONNX, banques en numpy ; reconnaissance du produit avant tout verdict. | Banque 10× plus petite (≈ 9 000 × 1 024 par produit) : calcul rapide sur un CPU à 2 cœurs, sans PyTorch. Le coreset glouton étant séquentiel, la banque 1 % est exactement le début de la sélection 10 % ; les deux sont mesurés (§ 9.8). Un modèle non supervisé n'a de sens que pour le produit appris. |
| D-P21 | **Mode haut rappel** = toutes les sorties du modèle (≥ 0,01) au lieu de RT-DETR ou d'une autre échelle. | Les prédictions de validation ne sont pas sur ce PC : impossible de régler et de mesurer un nouveau seuil honnêtement. Ce mode ne promet que ce qui est mesuré (rappel maximal de validation) et l'écrit ; les détections supplémentaires ne peuvent pas rendre une carte « NON CONFORME ». |
| D-P22 | Gerber : **lecteur RS-274X écrit pour le projet** plutôt que `gerbonara`/`pygerber`. | Pas de dépendance nouvelle (règle : ne pas installer de paquets inconnus) ; le sous-ensemble utile est petit et testé par l'aller-retour écriture → lecture des cartes synthétiques. |
| D-P23 | OCR : **modèles du zoo OpenCV** exécutés par OpenCV DNN, pas Tesseract / PaddleOCR / EasyOCR. | Rien à installer (OpenCV déjà présent), modèles officiels sous Apache-2.0, ≈ 36 Mo. Remplace D-P13 (« reporté ») ; reste expérimental faute de données réelles. |
| D-P24 | Évaluations **synthétiques** pour Gerber et OCR, présentées comme telles. | Aucun jeu public adapté (Gerber + photos ; marquages libres). Le synthétique sert à trouver les bogues et à mesurer les limites (taille des défauts, rotation, sérigraphie), pas à promettre une performance réelle. |
| D-P25 | Anomalies PCBA : **redresser la photo sur la référence de la carte identifiée** avant PatchCore, mais **seulement** si le cadrage diffère nettement (ou si aucun produit n'est reconnu). | Lève la limite « photo cadrée comme à l'apprentissage » (§ 9.8). Prudence : les seuils et l'AUROC 0,963 ont été mesurés **sans** redressement sur des photos de la station ; les photos cadrées comme la référence restent traitées comme mesuré (mais des photos de station peuvent dépasser 3° : 2 photos sur 4 dans l'essai, § 9.8). **Mesuré ensuite sur la moitié B** (396 photos jamais vues, § 9.8) : toutes les photos recadrées sont jugées (131 → 396) et les anomalies trouvées (35 % → 92 %), mais les fausses alarmes des photos redressées sont trop hautes pour pcb1 et pcb2, et sur les photos de station elles passent de 7,5 % à 14,5 %. Des seuils choisis sur photos redressées de la moitié A ont été essayés et **non déployés** : ils ramènent les fausses alarmes vers 5 % mais font manquer 80 à 90 % des anomalies de pcb1 / pcb2 redressés (§ 9.8, R4). L'échelle est mesurée en coordonnées normalisées (la référence est stockée à une autre résolution que les photos). |
| D-P26 | **C04 (YOLO11m) remplace C02** (02/12, Kaggle). C03 (21 classes) non retenu. | Règle fixée avant l'entraînement : installer seulement si l'erreur de comptage en **validation** bat celle de C02 (0,532). C04 : 0,506 ; C03 : 0,545. Le test, lu une fois, va dans le même sens (54,3 % contre 56,0 %). Coût : modèle 2 × plus gros (81 Mo), 6,7 s par photo sur ce PC au lieu de 2,2 s. |

---

## 8. Avancement

| Phase | Contenu | Statut |
|---|---|---|
| 1 — Audit | § 2 | ✅ |
| 2 — Priorisation | § 3 | ✅ |
| 3 — Architecture | § 4 | ✅ |
| 4a — Socle | restauration `pcbdet.data` (D-P15), environnement CPU, API, interface, stockage, PDF, CSV, tableau de bord | ✅ |
| 4b — Défauts | service E013 + gravité + verdict | ✅ |
| 4c — Identification | bibliothèque + ORB/RANSAC | ✅ |
| 4d — BOM | analyse CSV + comparaison | ✅ (attend le modèle de composants) |
| 4e — Assistant | contexte + fournisseur local + Claude vision optionnel | ✅ |
| 4f — Composants | données, Colab NB10, intégration, contrôle CPU | ✅ (comptage indicatif) |
| 5 — Évaluation | parité, test de fumée, latence, identification | ✅ partiel (§ 9) |
| 4g — Anomalies PCBA | Colab NB11, PatchCore / PaDiM, intégration CPU | ✅ (§ 9.8) ; EfficientAD ⏳ (NB11b prêt, quota GPU) |
| 4h — Haut rappel | option de sensibilité | ✅ (précision non mesurée) |
| 4i — Gerber | lecteur + recalage + différence | 🧪 synthétique |
| 4j — OCR | marquages des circuits intégrés | 🧪 synthétique |
| 6 — Guide | `docs/guide/GUIDE_TP_PCB_Intelligence.pdf` (refaire tout le projet pas à pas) | ✅ |
| 4k — Redressement PCBA | photo tournée / zoomée redressée sur la carte identifiée (28/11) | ✅ (§ 9.8) |

---

## 9. Résultats mesurés

### 9.1 Parité du pipeline reconstruit (2026-11-27)
Pipeline `pcbdet` (d'abord reconstruit, puis avec le `pcbdet.data` original restauré — même résultat) **contre** la copie autonome de la webapp qui a servi aux résultats publiés : 8 photos PKU × 2 échelles (×0,5 et auto) = 16 cas. **Mêmes nombres de détections, mêmes scores (écart 0,0000), boîtes à ≤ 0,3 px** (arrondi du facteur d'échelle).

### 9.2 Test de fumée du service (`scripts/plat_01_eval_folder.py`, `reports/platform/eval_pku_exemples_x05.json`)
10 photos PKU annotées, échelle ×0,5. **Ce n'est pas un benchmark** : 9 des 10 cartes ont servi à l'entraînement.

| Ensemble | Images | Défauts | Trouvés (IoU ≥ 0,1) | Bonne boîte (IoU ≥ 0,5) | Fausses alarmes / image |
|---|---|---|---|---|---|
| toutes | 10 | 48 | 97,9 % | 95,8 % | 0,1 |
| carte de test (11) seule | 1 | 5 | 100 % | 80 % | 0 |

Les chiffres de référence restent ceux du rapport partie 1 (test sur 6 476 défauts de cartes jamais vues).

### 9.3 Latence sur la machine actuelle (Ryzen 3 3200U, 2 cœurs, CPU)
* ≈ **0,4 s par tuile** (≈ 0,1 s sur le Ryzen 7 2700 du rapport).
* Photo PKU ≈ 2 300–3 000 px à ×0,5 : 4 à 9 tuiles → **1,7 à 4,2 s** ; moyenne 3,1 s sur les 10 photos.
* Échelle auto, quand elle surestime le facteur (×1,06) : 30 tuiles → ≈ 17 s.
* Requête HTTP complète (envoi, stockage, détection) : 2,2 s pour la carte 11.

### 9.4 Identification de carte (`scripts/plat_02_identify_eval.py`, `reports/platform/identify_eval_pku.json`)
Bibliothèque : 4 cartes PKU (01, 04, 07, 08) ; requêtes : autres photos de ces cartes et photos de 2 cartes absentes (11, 12), chacune en 6 variantes (originale, rotation 8° + ×0,7, rotation 180°, ×0,35, recadrage 70 %, sombre + flou).

| Requêtes | Résultat |
|---|---|
| 24 requêtes de cartes connues | **24 / 24 identifiées** (≥ 678 correspondances) |
| 24 requêtes de cartes inconnues | **24 / 24 rejetées** (≤ 11 correspondances) |
| Mauvaise carte proposée | **0** |
| Temps | ≈ 1 s par requête (4 cartes en bibliothèque) |

Limite : sur PKU, les photos d'une même carte sont la **même prise de vue** avec des défauts collés ; une vraie deuxième prise de vue (autre éclairage, autre appareil) reste à tester.

### 9.5 Audit du jeu de composants (`scripts/plat_10_components_data.py`, `reports/platform/components_dataset_audit.json`)
* 672 images (train 548 / val 44 / test 80), **toutes 640×640** (cartes entières étirées).
* ≈ 132 000 boîtes ; médiane ≈ 200 composants par image ; **côté médian d'un composant : 8 px** (5 % < 3,6 px).
* Classes très déséquilibrées : Resistor Jumper 37 054, Capacitor Jumper 32 376, Capacitor 18 946, Resistor 15 877, IC 7 597… jusqu'à Ferrite Bead 108.
* **Quasi-doublons du train** : 2 images de validation et 4 de test (exclues de l'export) ; 2 groupes identiques dans le train.
* **Annotations incomplètes** (planche `reports/platform/components_rf100_labels_example.jpg`) : précision et erreur de comptage mesurées seront pessimistes.

### 9.6 Tests automatiques
`pytest` : **28 tests verts** au 28/11 (20 au départ, puis Gerber, OCR, haut rappel, PCBA, redressement : `tests/test_new_modules.py`) — (11 d'origine ; 9 nouveaux : BOM, verdict, identification sur cartes synthétiques, API de bout en bout avec PDF, CSV, assistant, bibliothèque et suppression, fournisseur Claude avec faux client et repli local).

### 9.7 Détecteur de composants (Colab NB10, 2026-11-27 ; Kaggle K01, 2026-12-02 ; `reports/platform/components_training/`, `reports/platform/components_cpu_check.json`)
Données reconstruites sur Colab, **identiques** à l'audit du PC (SHA-256 des fichiers source et empreinte des étiquettes vérifiées). Classes « Resistor/Capacitor Jumper » fusionnées (19 classes). GPU T4.

| Expérience | Entraînement | mAP50 val | mAP50 test | mAP50-95 test | Rappel test | Seuil de comptage (val) | Erreur de comptage val | Erreur de comptage test |
|---|---|---|---|---|---|---|---|---|
| C01 YOLO11s 640 px | 79 époques (meilleure 49), 17 min | 0,411 | 0,370 | 0,223 | 0,399 | 0,10 | 62,8 % | 58,2 % |
| **C02 YOLO11s 1280 px** (retenu) | 68 époques (meilleure 38), 1 h | **0,438** | **0,447** | **0,289** | 0,495 | 0,20 | **53,2 %** | **56,0 %** |
| C03 YOLO11s 1280 px, 21 classes (Kaggle) | 70 époques (meilleure 40), 49 min | 0,410 | 0,399 | 0,250 | 0,448 | 0,15 | 54,5 % | 51,5 % |
| **C04 YOLO11m 1280 px** (Kaggle, **retenu**) | 72 époques (meilleure 42), 1 h 31 | **0,514** | **0,511** | **0,331** | **0,509** | 0,20 | **50,6 %** | 54,3 % |

*Erreur de comptage* = Σ |compté − annoté| / Σ annoté, par image et par type. Les annotations RF100 étant incomplètes, une partie des « en trop » sont de vrais composants : les deux mesures sont pessimistes, mais **elles disent clairement que le comptage n'est pas fiable composant par composant.**

* **1280 px aide** (+7,7 points de mAP50 au test, erreur de comptage −2 points) : cohérent avec la taille médiane de 8 px.
* **Bien reconnus** (test, erreur relative) : condensateurs électrolytiques 14 %, interrupteurs 14 %, boutons 34 %. **Mal reconnus** : réseaux de résistances (72 détectés pour 593 annotés), transistors, quartz et ferrites (très peu d'exemples).
* **C04 contre C02 (02/12, Kaggle, GPU T4)** : seul le modèle change (YOLO11m au lieu de YOLO11s, lot de 4 au lieu de 8 pour la mémoire). Validation : erreur de comptage 53,2 % → **50,6 %**, mAP50 0,438 → **0,514** ; test : mAP50 0,447 → **0,511**, erreur de comptage 56,0 % → **54,3 %**. Gain net en détection (+6,4 points de mAP50 au test), plus modeste en comptage (−1,7 point au test). C03 (21 classes) fait **moins bien en validation** (54,5 %) : la fusion des classes (D-P09) est confirmée. Données reconstruites sur Kaggle, identiques à l'audit (`data_identical_to_pc_audit: true`).
* **Contrôle sur ce PC** (ONNX + pré/post-traitement de la plateforme, CPU) : C04 erreur de comptage **54,8 %** contre 54,3 % sur Kaggle → l'intégration est fidèle. **Latence : 6,7 s par photo** (p90 7,4 s) sur le Ryzen 3 3200U. (C02 : 56,7 % contre 56,0 %, 2,2 s par photo, p90 2,4 s.)
* Figure : `reports/platform/components_example_test.jpg` (annotations à gauche, détections à droite).
* **Correctif trouvé pendant l'intégration** : la BOM ne comptait que les détections ≥ 0,5 alors que le seuil choisi sur la validation est 0,2 (0 résistance comptée sur l'image de test au lieu de 29) ; elle utilise désormais le même comptage que le module composants (D-P17).

### 9.7b D'où vient l'erreur de comptage ? (diagnostic de C04, 03/12, CPU ; `scripts/plat_33_components_diagnosis.py`, `reports/platform/components_diag/`)
But : chercher les **causes** avant de corriger (seuils, modèle plus gros…). C04 passé une fois sur la validation et le
test (seuil 0,01, prédictions gardées), puis analysé ; appariement boîte à boîte IoU ≥ 0,5, seuil déployé 0,20.

| Cause | Mesure (validation) |
|---|---|
| **Annotations incomplètes** | 49 % des détections n'ont aucune annotation ; les plus sûres sont **visiblement de vrais composants** (CI, condensateurs, connecteurs : planche `unmatched_val.jpg`) ; un tirage au hasard montre surtout de petits passifs réels (jugé à l'œil) |
| **Limite d'information** (image source 640 px) | composants < 4 px : 96 % manqués ; 4–6 px : 73 % ; > 40 px : 22 %. Les composants < 6 px font 40 % de la validation et 43 % du test, mais 26 % du train (cartes plus grandes réduites dans 640 px) |
| **Mauvais nom de type dans RF100** | sur certaines images, **toutes** les résistances sont nommées « Resistor Network » (boîtes de 4–9 px, comme les résistances ; les vrais réseaux font 13–20 px). 86 % des « réseaux » du train (3 095 boîtes, 51 images), 95 % de la validation, 91 % du test |
| **Confusion résistance ↔ condensateur** | ≈ 12 % des R/C appariés ; avec des types parfaits l'erreur passerait de 50,7 % à 44,4 % ; sans distinguer les types : 35,9 % |
| **Doublons** | chaque image de validation et de test est présente **deux fois** (21 et 38 cartes distinctes). Seule différence entre les deux copies : 307 (val) et 444 (test) boîtes nommées « résistance » dans l'une et « réseau » dans l'autre. Ce n'était pas détecté par l'audit (§ 9.5, qui cherchait seulement les doublons du train) |

**Étape A — jeu d'évaluation propre (sans nouveau modèle)** : une copie par carte, noms corrigés (image avec ≥ 20 « réseaux » plus nombreux que ses résistances → résistances).

| | Validation | Test |
|---|---|---|
| Erreur de comptage publiée (images en double) | 50,7 % | 54,8 % |
| Cartes distinctes | 53,0 % | 56,0 % |
| Cartes distinctes, noms corrigés | **48,0 %** (IC 95 % : 40,6–56,2) | **55,3 %** (48,3–61,8) |

* **Ce que peut dire la validation** : avec 21 cartes, l'intervalle fait ± 8 points ; l'écart C02 → C04 en validation (2,6 points) est **dans le bruit**. Le gain de C04 est surtout en détection (mAP50 test + 6,4).
* **Le modèle a appris l'erreur** : après correction, C04 continue d'appeler « réseau » des résistances (erreur « réseau » 1,9 en val) : il faut corriger le **train**, pas seulement l'évaluation.
* Seuils par type choisis sur la validation (essai) : test 54,8 % → 51,4 %. Gain réel mais petit, à faire **en dernier** (après correction du modèle), sur la validation propre.

### 9.8 Anomalies de cartes assemblées (Colab NB11 ; `reports/platform/pcba/`)
Moitié B du test VisA (jamais utilisée pour régler), 4 produits ; seuil choisi sur la moitié A (≈ 5 % de fausses alarmes
sur les cartes normales de A). I-AUROC : 1 = parfait, 0,5 = hasard.

| Méthode | pcb1 | pcb2 | pcb3 | pcb4 | Moyenne | Rappel au seuil | Fausses alarmes au seuil |
|---|---|---|---|---|---|---|---|
| PatchCore 10 % (référence) | 0,961 | 0,927 | 0,955 | 0,995 | 0,959 | 85 % | 8,5 % |
| **PatchCore 1 % (déployé)** | **0,968** | **0,931** | **0,960** | **0,995** | **0,963** | **83 %** | **7,5 %** |
| PaDiM | 0,843 | 0,865 | 0,849 | 0,991 | 0,887 | 57 % | 6 % |
| EfficientAD-S (anomalib, 8 000 pas, Kaggle 02/12) | 0,936 | **0,963** | 0,955 | 0,976 | 0,958 | 80 % | 5 % |

- **EfficientAD-S** (`kaggle/K02_efficientad.ipynb`, même code que `colab/NB11b_efficientad.ipynb`, un GPU T4, ≈ 34 min par produit ; `reports/platform/pcba/summary_efficientad.json`) : moyenne 0,958 contre **0,963** pour PatchCore 1 % ; meilleur sur pcb2 (0,963 contre 0,931), moins bon sur pcb1 (0,936 contre 0,968) et pcb4 (0,976 contre 0,995). Au seuil choisi sur A : 80 % d'anomalies trouvées, 5 % de fausses alarmes (PatchCore 1 % : 83 %, 7,5 %). Entraîné 8 000 pas au lieu des 70 000 de l'article (budget GPU) : résultat probablement sous-estimé. **Non installé** : pas de gain clair, et PatchCore tourne déjà sur ce CPU.
- Partie 2 (référence E100, PatchCore 10 %) : 0,964 → résultat reproduit.
- **Parité CPU** : 16 images, écart relatif maximal entre PyTorch (GPU, Colab) et ONNX (CPU, ce PC) : **0,01 %**.
- **Reconnaissance du produit** : 4 photos complètes sur 4 attribuées au bon produit. Une carte synthétique quelconque est
  rejetée (« produit inconnu ») — testé dans `tests/test_new_modules.py`.
- **Temps sur ce PC** : ≈ 1,1 s pour une image 256 px, ≈ 2,5 s pour une photo complète (reconnaissance comprise).
- Photo de démonstration pcb1 : score 1,03 sous le seuil 1,10 → **manquée** (le rappel au seuil n'est que 69 % sur pcb1).
- Coreset : 10 % = ≈ 92 000 patchs par produit (≈ 4 min 30 de calcul glouton sur T4), 1 % = ≈ 9 200 patchs (début de la même sélection). Banque 1 % : 19 Mo par produit (float16) ; réseau ONNX 106 Mo.
- **Essai de bout en bout** (photo pcb3 avec broches tordues, interface) : produit pcb3 reconnu, score 1,67 pour un seuil 1,04, zone A1 sur les broches, verdict « À VÉRIFIER », 13 composants, 6,1 s au total. L'OCR, lancé sur les circuits intégrés de cette vraie photo, a lu « 3362 » (juste, potentiomètre) mais « 309H » au lieu de « LM393 » : exemple réel de la limite de l'OCR (§ 9.11).
- Figures : `reports/platform/pcba/demo_pcb1..4.jpg`, `reports/platform/guide/annotee_pcba_anomalie.jpg`. Données : `summary.json`, `cpu_parity.json`, `onnx_check.json`.

**Redressement sur la carte identifiée** (28/11, `scripts/plat_24_pcba_alignment_eval.py`, `reports/platform/pcba/alignment_eval.json`).
Bibliothèque = les 4 photos de référence VisA (normales). Pour chaque produit, la photo d'anomalie (moitié B, autre photo que la référence) et la photo de référence elle-même, chacune sous 9 cadrages : droite, rotations 5°, 12° (+ ×0,8, assombrie), 25°, 45°, 90°, 180°, ×0,7, 8° (+ ×1,15, éclaircie). 72 cas, ≈ 8 min sur ce PC.

| 72 cas (36 anomalies, 36 normales) | sans redressement | avec redressement (politique déployée) |
|---|---|---|
| Identification de la carte | 72 / 72 | 72 / 72 |
| Anomalies jugées (produit reconnu) | 15 / 36 | **36 / 36** |
| Anomalies détectées | 13 / 36 | **34 / 36** |
| Normales jugées CONFORME | 5 / 36 | **35 / 36** |
| Mauvais produit | 0 | 0 |

- Redressement appliqué dans 65 cas sur 72. Les 2 anomalies manquées concernent la photo pcb1, juste sous le seuil 1,10 : tournée de 180° (elle est alors cadrée comme la référence, donc **non** redressée : 1,08) et réduite à ×0,7 (redressée : 1,08). C'est le rappel faible connu de pcb1 (69 %). 1 fausse alarme : la référence pcb1 tournée de 12°, réduite et assombrie (1,11 pour 1,10).
- Sans redressement, une rotation de 5° suffit déjà à faire passer les cartes normales au-dessus du seuil (pcb2 : 0,86 → 1,12) et une rotation de 25° ou plus rend le plus souvent le produit « inconnu » (quand il est reconnu, comme pcb4 à 90°, la carte normale sort en fausse alarme : 1,81).
- **Les photos de la station ne sont pas toujours laissées telles quelles** : sur les 4 photos d'anomalie VisA non modifiées, 2 sont redressées — pcb1 (photo **retournée de 180°** par rapport à la référence : score 1,03 manqué → 1,62 détecté) et pcb4 (3,25° : 1,25 → 1,56). Les seuils n'ayant pas été mesurés sur des photos redressées, cela fait partie de ce qui reste à mesurer.
- Les photos transformées sont synthétiques (rotation numérique, bords en miroir), pas de vraies prises de vue sous un autre angle (pas de perspective, pas d'ombres différentes).

**Redressement sur des photos jamais vues : moitié B de VisA** (28/11, `colab/NB12_visa_moitie_B.ipynb` sur Colab **CPU** pour récupérer les 396 photos originales, puis `scripts/plat_26_pcba_alignment_halfB.py` sur ce PC avec les modèles et le code déployés ; `reports/platform/pcba/alignment_halfB.json`, ≈ 80 min, reprise possible après interruption). 396 photos (196 anomalies, 200 normales), jamais utilisées pour les banques ni les seuils. Chaque photo est analysée telle quelle (« station ») et après un recadrage synthétique tiré au hasard (graine 2611 : rotation ±30°, plus 90/180/270° une fois sur quatre, ×0,75 à ×1,15, luminosité ±20 %), sans puis avec redressement. Identification : 396 / 396 dans les deux cas.

| Moitié B, 396 photos | photos jugées | anomalies détectées | fausses alarmes (normales) | I-AUROC (jugées) |
|---|---|---|---|---|
| Station, sans redressement | 393 | 81,6 % | **7,5 %** | 0,952 |
| Station, politique déployée (80 photos redressées) | 393 | 88,8 % | **14,5 %** | 0,931 |
| Recadrée, sans redressement | 131 | 35,2 % | 26 % | 0,706 |
| Recadrée, politique déployée (384 redressées) | **396** | **91,8 %** | **32 %** | 0,853 |

Par produit, fausses alarmes avec redressement : station pcb1 **34 %** (6 % sans ; 64 photos pcb1 sur 100 sont redressées), pcb2 10 %, pcb3 10 %, pcb4 4 % (inchangés) ; recadrée pcb1 40 %, pcb2 **70 %**, pcb3 10 %, pcb4 8 %.

- **Ce que le redressement apporte** : toute photo d'une carte identifiée est jugée (131 → 396 sur les photos recadrées) et les anomalies sont trouvées (35 % → 92 %). Pour pcb3 et pcb4, le résultat redressé est aussi bon que sur photo droite (fausses alarmes 10 % et 8 %, AUROC 0,94 et 0,99).
- **Ce qu'il coûte** : les seuils ont été choisis sur des photos **non redressées** ; une photo redressée (interpolation, bords recopiés, cadrage de la référence) donne des scores plus hauts sur les cartes normales de pcb1 et pcb2. Sur les photos de la station elles-mêmes, la politique déployée **double les fausses alarmes** (7,5 % → 14,5 %), presque entièrement à cause de pcb1, dont les photos sont souvent tournées de plus de 3° par rapport à la photo de référence.
- Variante « redresser seulement si le produit n'est pas reconnu » (calculée après coup sur ces mêmes données, donc optimiste) : station 83,2 % / 7,5 % (comportement mesuré conservé), mais recadrée 94,9 % / **53 %** de fausses alarmes. Aucune des deux politiques n'est bonne pour pcb1 et pcb2 redressés.
- **Essai : seuils choisis sur des photos redressées de la moitié A** (28/11, `colab/NB13_visa_moitie_A.ipynb` sur Colab CPU, 406 photos ; `scripts/plat_27_pcba_aligned_thresholds.py` ; `reports/platform/pcba/aligned_thresholds.json`, ≈ 40 min). Même règle que les seuils déployés (5 % des photos normales de A au-dessus), mais sur les photos de A que la politique redresse (photos de station + recadrage aléatoire, graine 1611 ; 49 à 61 normales redressées par produit). Nouveaux seuils : pcb1 1,10 → 1,66 ; pcb2 0,95 → 1,77 ; pcb3 1,04 → 1,08 ; pcb4 1,03 → 1,21. Vérifiés sur la moitié B à partir des scores enregistrés (le produit reconnu et le score ne dépendent pas du seuil) :

| Moitié B, politique déployée | anomalies trouvées (seuils actuels → redressés) | fausses alarmes (actuels → redressés) |
|---|---|---|
| Photos de station (396) | 88,8 % → 69,9 % | 14,5 % → 8,5 % |
| Photos recadrées (396) | 91,8 % → 44,4 % | 32 % → 3,5 % |
| dont pcb1 / pcb2 recadrées | 90 % / 98 % → **10 % / 12 %** | 40 % / 70 % → 4 % / 4 % |
| dont pcb3 / pcb4 recadrées | 82 % / 98 % → 74 % / 80 % | 10 % / 8 % → 6 % / 0 % |

- **Conclusion : un seuil ne corrige pas pcb1 et pcb2 redressés.** Les fausses alarmes reviennent vers 5 %, mais presque toutes les anomalies sont alors manquées. Le score lui-même sépare mal une photo redressée normale d'une anormale pour ces deux produits : I-AUROC des photos redressées de la moitié A 0,79 (pcb1) et 0,69 (pcb2), contre 0,91 (pcb3) et 0,96 (pcb4) ; la moitié B donne la même image (0,79 et 0,72). Les nouveaux seuils **n'ont pas été déployés** : pour un outil d'inspection, une fausse alarme coûte une vérification visuelle, une anomalie manquée part chez le client.
- La politique déployée n'a pas été modifiée (D-P25). Conséquence pratique : sur une photo **redressée** de pcb1 ou pcb2, une alarme (« À VÉRIFIER ») est souvent fausse et doit être confirmée à la main ; pour pcb3 et pcb4, le redressement est fiable. Pistes non faites : apprendre les banques de pcb1 / pcb2 avec des photos d'apprentissage redressées (Colab GPU), ou une tolérance de rotation par produit choisie sur la moitié A (les photos de station de pcb1 sont souvent tournées de plus de 3° et sont mieux jugées sans redressement).
- **Essai : tolérance de redressement par produit, puis orientations apprises** (01/12, CPU ; `scripts/plat_28_pcba_alignment_tolerance.py` → `reports/platform/pcba/alignment_tolerance.json`, `scripts/plat_29_pcba_orientations.py` → `reports/platform/pcba/orientations.json`). Choix sur la moitié A (même recadrage aléatoire, graine 1611), vérification sur la moitié B ; modèles et seuils inchangés. Contrôle : la décision de redresser recalculée sur la moitié B est identique à celle de `plat_26` pour 792 / 792 photos.
  - **Tolérance par produit** (grille rotation 3–30° ou aucune limite × échelle 10–20 % × décalage 8–16 %, critère rappel − fausses alarmes sur A) : seul pcb1 change (plus de limite de rotation) ; pcb2 (décalage 16 %) ne change rien sur B ; pcb3 et pcb4 gardent la tolérance déployée.
  - **La vraie cause pour pcb1** : l'identification est juste, mais VisA a photographié pcb1 **dans deux orientations** (connecteur en haut comme la référence : 38 / 102 photos de station de A ; connecteur en bas, tourné de 180° : 64 / 102 ; même proportion sur B). La banque PatchCore a appris les deux. La politique déployée retournait chaque photo « connecteur en bas » pour la mettre comme la référence : son éclairage et ses ombres se retrouvent là où aucune photo d'apprentissage ne les avait. pcb2 et pcb3 n'ont que 1 à 3 photos à 180°, pcb4 aucune.
  - **Correction essayée** (`pcba.py`, champ `orientations` de `model.json`, orientation retenue si ≥ 10 % des photos de station de A) : la rotation est mesurée depuis l'orientation apprise la plus proche, et une photo à redresser l'est vers cette orientation. Résultat pcb1 sur la moitié B :

| pcb1, moitié B | anomalies trouvées (déployé → orientations) | fausses alarmes (déployé → orientations) | photos redressées |
|---|---|---|---|
| Photos de station (98) | 92 % → 69 % | **34 % → 8 %** | 64 → 1 |
| Photos recadrées (98) | 90 % → 88 % | 40 % → 40 % | 97 → 94 |

  - **Non déployé** (règle fixée avant de regarder B : rappel − fausses alarmes pas moins bon sur les deux variantes ; recadrées 0,50 → 0,47). Sur les photos de station, c'est en fait « ne plus redresser pcb1 » : on revient au comportement mesuré sans redressement (moins d'anomalies trouvées, beaucoup moins de fausses alarmes). Sur les photos recadrées, redresser **dans la bonne orientation** ne baisse pas les fausses alarmes : le retournement explique les photos de station, mais le redressement lui-même (interpolation, bords recopiés, changement d'échelle) rend encore les cartes pcb1 normales « anormales ». Aucun `model.json` n'a de champ `orientations` : l'analyseur se comporte exactement comme avant (28 tests + 1 nouveau passent). Piste restante : apprendre les banques de pcb1 / pcb2 avec des photos d'apprentissage redressées (Colab GPU).

### 9.9 Mode haut rappel (cartes nues)
* Mesuré en validation (`models/final/pcb_detector_thresholds.json`, colonne `max_recall`) : rappel maximal atteignable par classe de 84 % (rayure) à 100 % (trou manquant, trou décentré), contre ≈ 90 % au seuil standard.
* Essai de fonctionnement sur **une** photo DeepPCB (groupe 00041, 10 défauts annotés, téléchargée depuis le dépôt public) : standard 10/10 défauts trouvés, 0 fausse alarme ; haut rappel 10/10 et **2 détections supplémentaires, toutes deux fausses**. Une seule image : ce n'est pas une mesure de précision.

### 9.10 Gerber contre photo — cartes synthétiques (`scripts/plat_30_gerber_synthetic.py`, `reports/platform/gerber/`)
30 cartes (une sur deux « difficile » : sérigraphie blanche, flou σ 1,6, bruit σ 8, photo tournée de 90° ou 180°), 10 défauts injectés par carte (3 coupures, 3 îlots de cuivre, 2 morsures, 2 éperons).

| Défauts | Tolérance 0,10 mm (défaut) | Tolérance 0,05 mm |
|---|---|---|
| coupures 0,25–0,5 mm (simples / difficiles) | 91 % / 100 % | 91 % / 100 % |
| îlots Ø 0,5–0,9 mm (simples / difficiles) | 93 % / 100 % | 93 % / 100 % |
| morsures r 0,12–0,18 mm (simples / difficiles) | 7 % / 7 % | 33 % / 37 % |
| éperons 0,15–0,2 mm (simples / difficiles) | 0 % / 0 % | 17 % / 27 % |
| fausses alarmes par carte (simples / difficiles) | 0 / 2,4 | 0 / 2,7 |

Alignement correct sur les 30 cartes (ECC ≥ 0,99), y compris les photos tournées ; ≈ 1,5 s par carte sur ce PC. Les fausses alarmes viennent de la sérigraphie (blanche, prise pour du cuivre). Deux bogues corrigés pendant l'évaluation : un seuil d'Otsu unique séparait le fond de la carte au lieu du cuivre (alignement raté sur 5 cartes sur 6) ; un affinage raté effaçait un bon alignement grossier.

### 9.11 OCR des marquages — puces synthétiques (`scripts/plat_31_ocr_check.py`, `reports/platform/ocr/`)
60 puces (références du type LM358, ATMEGA328P + code date + lot), une sur deux « difficile » (encre grise peu contrastée, reflet, flou, boîtier de 40 à 90 px de haut), orientation au hasard.

| | Caractères justes | Lignes exactes | Puces droites | Puces tournées |
|---|---|---|---|---|
| simples | 78 % | 77 % | 100 % | 76 % |
| difficiles | 38 % | 23 % | 58 % | 33 % |

Sans la recherche d'orientation (première version), les puces tournées tombaient à 30 % de caractères justes. Sur la carte de démonstration RF100 (640 px), les 2 circuits intégrés détectés sont trop petits (24 px) ou illisibles : la plateforme l'indique au lieu d'inventer une référence.

---

## 10. Limites et problèmes ouverts

1. **Nouvelle station = adaptation nécessaire** (2 % des défauts trouvés sans adaptation, 71 % avec 10 images annotées, 84 % avec 53). La plateforme ne change rien à ce point ; le détecteur de composants aura probablement le même problème.
2. **Petits défauts (< 16 px)** : 50 % trouvés seulement (rapport partie 1).
3. **Code de préparation des données** : restauré (D-P15) dans sa version du 9 nov. ; les scripts `p1_00`–`p1_04`, `p1_12` peuvent de nouveau tourner, à condition de retélécharger les jeux bruts dans `data/raw/`.
4. **Anomalies PCBA** : une photo tournée ou zoomée n'est jugée que si la carte est **identifiée** dans la bibliothèque (elle est alors redressée sur la référence, D-P25) ; sans identification, la photo doit être cadrée comme à l'apprentissage. Le redressement est une similitude (rotation, échelle, translation) : une photo prise **en biais** (perspective) n'est pas corrigée. Fausses alarmes après redressement, mesurées sur la moitié B de VisA (§ 9.8) : bonnes pour pcb3 et pcb4 (≈ 10 %), trop hautes pour pcb1 (34–40 %) et pcb2 (jusqu'à 70 % sur photos recadrées) ; des seuils choisis sur photos redressées ne corrigent pas ce point (les anomalies sont alors manquées : le score redressé sépare mal ces deux produits, § 9.8) ; sur les photos de la station, la politique déployée fait passer les fausses alarmes de 7,5 % à 14,5 %. 4 produits seulement (VisA pcb1–pcb4) ; une nouvelle carte demande ≈ 100 à 900 photos normales et un passage sur Colab. Le modèle supervisé YOLO-seg de la partie 2 n'est pas réintégré (il apprenait les défauts de VisA, pas une carte quelconque).
5. **Composants** : précision modeste (mAP50 test 0,45) et **comptage approximatif** (≈ 56 % d'erreur relative par type) ; petits CMS et réseaux de résistances souvent manqués ; un seul jeu de données ; jamais testé sur de vraies photos de station (R2).
6. **BOM** : ne vérifie que des **nombres par type**, pas les valeurs, les références ni la polarité.
7. **Assistant local** : réponses à base de règles ; pas de compréhension de l'image au-delà des détecteurs.
8. **Échelle auto** peu fiable sur certaines photos (A5).
9. **Gerber et OCR** : validés sur données synthétiques seulement ; la sérigraphie crée de fausses alarmes Gerber ; l'OCR ne lit que lettres et chiffres et rate souvent les marquages peu contrastés.
10. **Sécurité** : serveur prévu pour un poste local (127.0.0.1), sans authentification. À ajouter avant toute exposition réseau.
11. **Licences** : PKU et certains jeux de soudure n'ont pas de licence explicite ; la licence exacte de RF100 « printed-circuit-board » est à confirmer sur Roboflow avant un usage commercial.

---

## 11. Feuille de route

| Étape | Contenu | Besoin |
|---|---|---|
| R1 | ~~Exécuter NB10, intégrer l'ONNX, mesurer la latence CPU~~ — **fait** (§ 9.7) ; ~~C03, modèle plus grand~~ faits (C04 installé, D-P26) ; reste : des tuiles pour les petits CMS | GPU (Colab ou Kaggle) |
| R2 | Tester composants + BOM sur de vraies photos de cartes assemblées (prises au téléphone) | quelques photos + leurs BOM |
| R3 | ~~Brancher un VLM~~ — Claude vision prêt (D-P16) ; reste : l'activer (clé API, accord pour envoyer les photos) et l'évaluer sur des questions réelles | clé API |
| R4 | ~~Anomalies PCBA~~ — **fait** (PatchCore 1 %, § 9.8) ; ~~redressement~~ fait (D-P25) ; ~~mesurer les fausses alarmes du redressement sur la moitié B~~ fait (§ 9.8 : 7,5 % → 14,5 % sur photos de station, pcb1 et pcb2 trop hauts) ; ~~seuils sur photos redressées~~ essayé, non déployé (rappel pcb1 / pcb2 effondré, § 9.8) ; ~~tolérance par produit / orientations apprises~~ essayé, non déployé (pcb1 photographié dans 2 orientations ; recadrées inchangées, § 9.8) ; reste : banques pcb1 / pcb2 apprises avec des photos redressées (Colab GPU), ajouter un produit à partir de photos de la station | VisA sur Colab ; photos normales d'une carte |
| R5 | ~~Haut rappel, PaDiM~~ — **faits** (§ 9.8, § 9.9) ; ~~EfficientAD~~ fait (Kaggle, § 9.8, non installé) ; reste : la précision du haut rappel sur les prédictions de validation | — |
| R1b | ~~C03~~ — **fait** (Kaggle 02/12) : moins bon que C02 et C04 en validation, non installé (D-P26) | — |
| R6 | ~~OCR~~ — **expérimental fait** (§ 9.11) ; reste : l'évaluer sur de vraies photos haute résolution de circuits intégrés | photos de puces |
| R7 | ~~Gerber~~ — **expérimental fait** (§ 9.10) ; reste : le tester sur de vraies cartes nues avec leur Gerber, masquer la sérigraphie | Gerber + photos de la même carte |
| R8 | ~~Réécrire les modules de préparation de données perdus~~ — fait par restauration (D-P15) | — |
| R9 | Authentification, multi-postes, PostgreSQL si la plateforme sort du poste local | — |

---

## 12. Lancer la plateforme

```bash
# une fois (Python 3.12+ ; sur cette machine : Python 3.14)
py -m venv .venv
./.venv/Scripts/python.exe -m pip install numpy opencv-python onnxruntime scikit-image pyyaml fastapi "uvicorn[standard]" python-multipart reportlab
./.venv/Scripts/python.exe -m pip install -e . --no-deps

# lancer
./.venv/Scripts/python.exe -I app/server.py          # ouvre http://127.0.0.1:8000

# tests
./.venv/Scripts/python.exe -m pip install pytest httpx scikit-learn pycocotools pandas
./.venv/Scripts/python.exe -I -m pytest -q tests
```
Fichiers de la plateforme : `app/` (serveur + interface), `src/pcbdet/service/` (modules), `scripts/plat_*.py` (données, évaluation, notebook), `docs/PLATEFORME.md` (ce document), `reports/platform/` (résultats). Données d'exécution : `var/` (non versionné).
