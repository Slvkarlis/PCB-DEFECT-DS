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

### E — Identification de carte ✅
* **Méthode** : points ORB de la photo appariés à ceux de chaque carte de référence, puis vérification géométrique RANSAC (même principe que `reference/registration.py`). Même dessin de carte → des centaines de correspondances cohérentes ; autre dessin → une dizaine au plus.
* **Règle** : identifiée si ≥ 40 correspondances et ≥ 1,5× la deuxième carte ; sinon « inconnue » avec les candidats.
* **Bibliothèque** : onglet « Cartes » (photo de référence, nom, révision, type, BOM optionnelle). Une carte reconnue apporte sa BOM à l'inspection.

### A — Détection de composants ✅ (expérimental : comptage indicatif)
* **Données** : RF100 « printed-circuit-board » (Roboflow 100, miroir Hugging Face `Francesco/printed-circuit-board`, sommes SHA-256 vérifiées). Audit : § 9.5.
* **Modèle** : YOLO11s séparé du détecteur de défauts (D-P03), entraîné sur Colab (`colab/NB10_composants.ipynb`), exporté en ONNX.
* **Plan d'expériences** : C01 (640 px) / C02 (1280 px) / C03 (1280 px, 21 classes d'origine, **non exécuté**, D-P18). Choix **sur la validation** par l'erreur de comptage (ce qui sert à la BOM) ; test lu une fois. **Retenu : C02** (§ 9.7).
* **Information sur chaque composant** : rôle habituel de chaque type (`components.CATALOG`) — connaissance générale, pas une sortie de modèle.
* **État** : modèle C02 intégré (`models/components/`), ONNX sur CPU, 2,2 s par photo sur ce PC. Le comptage reste **approximatif** (erreur relative ≈ 56 % par type sur le test) : la BOM l'affiche à côté de chaque résultat.

### B — Vérification BOM ✅ (logique) / dépend de A
* **Entrée** : CSV (virgule, point-virgule ou tabulation) ; colonnes reconnues en français et en anglais (Designator/Référence, Quantity/Qté, Type, Comment/Valeur…). Plages « R5-R7 » développées. Type déduit du texte, sinon du préfixe du repère (R → résistance, C → condensateur, U → circuit intégré…).
* **Sortie** : par type, attendu / détecté / écart / statut (OK, manquant, en trop, non vérifiable) et un verdict CONFORME / ÉCARTS / NON VÉRIFIABLE.
* **Honnêteté** : un écart n'est pas une preuve (composant caché, mal éclairé ou non appris) ; les **valeurs**, les **références exactes** et la **polarité** sont listées comme « non vérifiables sur image ».

### C — Assistant ✅ (local) / Claude vision ✅ optionnel, désactivé par défaut
* **Architecture** : `build_context()` résume l'inspection (défauts avec gravité, confiance et zone ; composants ; BOM ; carte identifiée ; limites) → un **fournisseur** répond.
* **Réponse en trois parties**, toujours : *observé par les modèles* / *interprétation* (connaissance générale) / *à vérifier* (contrôle électrique ou visuel proposé).
* **Fournisseur actuel** : `LocalProvider`, à base de règles, sans modèle de langage (résumé, explication d'un défaut, localisation, composants, BOM, carte). Il ne « voit » rien d'autre que les sorties des détecteurs.
* **Claude (vision)** : `ClaudeProvider` (modèle `claude-opus-5-5`) reçoit le même contexte **plus la photo** (≤ 1568 px) ; un schéma JSON impose les trois parties ; le repli serveur `fallbacks` est activé. **Désactivé par défaut** : il ne s'active qu'avec `PCB_ASSISTANT=claude`, le paquet `anthropic` et des identifiants Anthropic (D-P16). Toute erreur (réseau, quota, refus) renvoie la réponse locale, signalée comme telle. Testé avec un faux client (pas d'appel réel : pas de clé sur ce PC).

### D — Plan (Gerber) vs carte réelle 🧪 ⏳
Planifié en dernier, explicitement expérimental. Piste : rendu de la couche cuivre avec `gerbonara` ou `pygerber`, recalage avec le code existant (ORB + ECC), différence. Risque connu : la comparaison à une carte de référence **photographiée** déclenchait déjà 69 % d'alarmes sur les cartes normales (rapport partie 2) ; comparer un **dessin** à une photo est plus difficile.

### Plateforme ✅
Interface (inspection, superposition des boîtes, tableau cliquable, assistant, BOM), historique, tableau de bord (verdicts, taux de non-conformité, défauts par type et par jour, composants, par carte), rapport PDF, export CSV par inspection et de tout l'historique.

---

## 6. Modèles, algorithmes et jeux de données

| Usage | Modèle / algorithme | Données | Licence | Où |
|---|---|---|---|---|
| Défauts carte nue | YOLO26s E013, tuiles 640 px, ONNX | DsPCBSD+, PKU, DeepPCB (test PCB-Defect) | CC BY 4.0 / sans licence explicite / MIT | `models/final/` |
| Composants | YOLO11s C02 (1280 px, 19 classes) | RF100 printed-circuit-board | carte HF « cc » ; RF100 diffusé en CC BY 4.0 (à confirmer sur la page Roboflow) | `models/components/` |
| Identification | ORB + RANSAC (OpenCV) | 1 photo de référence par carte | — | `var/boards/` |
| Assistant | règles + contexte (VLM à choisir) | — | — | `service/assistant.py` |
| Anomalies PCBA | PatchCore, YOLO11s-seg (poids absents) | VisA pcb1–4 | CC BY 4.0 | à réentraîner |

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
| D-P18 | **C03 (21 classes) non exécuté** ; C02 retenu sur la validation. | Sans Drive monté, une coupure de la session Colab aurait tout perdu ; C02 suffisait pour intégrer le module. La fusion reste justifiée par la planche d'exemples ; l'ablation est à refaire (R1). |
| D-P19 | Sur Colab, le jeu de composants est **reconstruit depuis Hugging Face** quand le zip n'est pas sur Drive, avec contrôle d'identité. | L'envoi de 126 Mo depuis le PC n'était pas nécessaire ; l'empreinte des étiquettes prouve que c'est le même jeu. |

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
| Suite | anomalies PCBA, haut rappel, PaDiM/EfficientAD, OCR, Gerber | ⏳ |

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
`pytest` : **20 tests verts** (11 d'origine ; 9 nouveaux : BOM, verdict, identification sur cartes synthétiques, API de bout en bout avec PDF, CSV, assistant, bibliothèque et suppression, fournisseur Claude avec faux client et repli local).

### 9.7 Détecteur de composants (Colab NB10, 2026-11-27 ; `reports/platform/components_training/`, `reports/platform/components_cpu_check.json`)
Données reconstruites sur Colab, **identiques** à l'audit du PC (SHA-256 des fichiers source et empreinte des étiquettes vérifiées). Classes « Resistor/Capacitor Jumper » fusionnées (19 classes). GPU T4.

| Expérience | Entraînement | mAP50 val | mAP50 test | mAP50-95 test | Rappel test | Seuil de comptage (val) | Erreur de comptage val | Erreur de comptage test |
|---|---|---|---|---|---|---|---|---|
| C01 YOLO11s 640 px | 79 époques (meilleure 49), 17 min | 0,411 | 0,370 | 0,223 | 0,399 | 0,10 | 62,8 % | 58,2 % |
| **C02 YOLO11s 1280 px** (retenu) | 68 époques (meilleure 38), 1 h | **0,438** | **0,447** | **0,289** | 0,495 | 0,20 | **53,2 %** | **56,0 %** |
| C03 (21 classes) | non exécuté (D-P18) | — | — | — | — | — | — | — |

*Erreur de comptage* = Σ |compté − annoté| / Σ annoté, par image et par type. Les annotations RF100 étant incomplètes, une partie des « en trop » sont de vrais composants : les deux mesures sont pessimistes, mais **elles disent clairement que le comptage n'est pas fiable composant par composant.**

* **1280 px aide** (+7,7 points de mAP50 au test, erreur de comptage −2 points) : cohérent avec la taille médiane de 8 px.
* **Bien reconnus** (test, erreur relative) : condensateurs électrolytiques 14 %, interrupteurs 14 %, boutons 34 %. **Mal reconnus** : réseaux de résistances (72 détectés pour 593 annotés), transistors, quartz et ferrites (très peu d'exemples).
* **Contrôle sur ce PC** (ONNX + pré/post-traitement de la plateforme, CPU) : erreur de comptage **56,7 %** contre 56,0 % sur Colab → l'intégration est fidèle. **Latence : 2,2 s par photo** (p90 2,4 s) sur le Ryzen 3 3200U.
* Figure : `reports/platform/components_example_test.jpg` (annotations à gauche, détections à droite).
* **Correctif trouvé pendant l'intégration** : la BOM ne comptait que les détections ≥ 0,5 alors que le seuil choisi sur la validation est 0,2 (0 résistance comptée sur l'image de test au lieu de 29) ; elle utilise désormais le même comptage que le module composants (D-P17).

---

## 10. Limites et problèmes ouverts

1. **Nouvelle station = adaptation nécessaire** (2 % des défauts trouvés sans adaptation, 71 % avec 10 images annotées, 84 % avec 53). La plateforme ne change rien à ce point ; le détecteur de composants aura probablement le même problème.
2. **Petits défauts (< 16 px)** : 50 % trouvés seulement (rapport partie 1).
3. **Code de préparation des données** : restauré (D-P15) dans sa version du 9 nov. ; les scripts `p1_00`–`p1_04`, `p1_12` peuvent de nouveau tourner, à condition de retélécharger les jeux bruts dans `data/raw/`.
4. **Partie 2 non disponible** sur cette machine (A2).
5. **Composants** : précision modeste (mAP50 test 0,45) et **comptage approximatif** (≈ 56 % d'erreur relative par type) ; petits CMS et réseaux de résistances souvent manqués ; un seul jeu de données ; jamais testé sur de vraies photos de station (R2).
6. **BOM** : ne vérifie que des **nombres par type**, pas les valeurs, les références ni la polarité.
7. **Assistant local** : réponses à base de règles ; pas de compréhension de l'image au-delà des détecteurs.
8. **Échelle auto** peu fiable sur certaines photos (A5).
9. **Sécurité** : serveur prévu pour un poste local (127.0.0.1), sans authentification. À ajouter avant toute exposition réseau.
10. **Licences** : PKU et certains jeux de soudure n'ont pas de licence explicite ; la licence exacte de RF100 « printed-circuit-board » est à confirmer sur Roboflow avant un usage commercial.

---

## 11. Feuille de route

| Étape | Contenu | Besoin |
|---|---|---|
| R1 | ~~Exécuter NB10, intégrer l'ONNX, mesurer la latence CPU~~ — **fait** (§ 9.7) ; reste : C03 (effet de la fusion) et un modèle plus grand ou des tuiles pour les petits CMS | Colab |
| R2 | Tester composants + BOM sur de vraies photos de cartes assemblées (prises au téléphone) | quelques photos + leurs BOM |
| R3 | ~~Brancher un VLM~~ — Claude vision prêt (D-P16) ; reste : l'activer (clé API, accord pour envoyer les photos) et l'évaluer sur des questions réelles | clé API |
| R4 | Réentraîner les modèles de la **partie 2** (PatchCore, YOLO-seg) et les brancher comme module « anomalies PCBA » | VisA + Colab |
| R5 | Mode **haut rappel** (RT-DETR E009 ou tuiles à ×0,75) mesuré sur le même test ; PaDiM / EfficientAD contre PatchCore | jeux P1 / VisA + Colab |
| R6 | **OCR** sur recadrages de circuits intégrés (essai sur quelques images avant toute intégration) | photos haute résolution |
| R7 | **Gerber** : rendu + recalage + différence, marqué expérimental | fichiers Gerber + photos de la même carte |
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
