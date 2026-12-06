# Chapitre 0 — Introduction : ce cours, et comment le lire

> Ce cours raconte un projet réel de vision par ordinateur, du début à la fin : détecter les défauts sur des circuits imprimés, nus (Partie 1) puis assemblés (Partie 2). Il part de votre première tentative et de ses 5 problèmes. Chaque idée y est **testée par une expérience** avant d'être retenue, et chaque résultat est donné avec ses limites.

---

## À qui s'adresse ce cours

À quelqu'un qui veut **comprendre** ce qui a été fait, pas seulement en lire les conclusions. Aucune connaissance préalable en apprentissage automatique n'est supposée.

Chaque notion importante est expliquée trois fois :
- **Pour un enfant de 10 ans** : l'idée, avec une image du quotidien ;
- **Pour un adulte de 25 ans** : le fonctionnement précis, les chiffres, les choix techniques ;
- **Quand / Pourquoi / Comment** : quand s'en servir, pourquoi ça marche, et comment c'est fait dans le code.

On peut lire seulement la première partie de chaque section pour une vue d'ensemble, ou tout lire pour être capable de refaire le projet.

---

## Ce que le projet a produit, en résumé

**Partie 1 — circuits nus.**
- Un détecteur qui fonctionne **quelle que soit la taille de la photo**, tourne sur un **PC ordinaire** (0,1 s par tuile de 640 px), et trouve **85 défauts sur 100** avec une boîte correcte sur des cartes jamais vues, pour 0,3 fausse alarme par image.
- Face à votre première tentative, sur les mêmes photos : 97 % de défauts trouvés au lieu de 88 %, et 1,3 fausse alarme par photo au lieu de 5,8.
- Sur une **station d'inspection inconnue**, le détecteur échoue (2 %). En revanche, **10 images annotées** de cette station suffisent pour atteindre 71 %, et 53 images pour atteindre 84 %.

**Partie 2 — cartes assemblées.** La combinaison d'une détection d'**anomalies** (PatchCore, qui n'apprend que sur des cartes normales) et d'une détection **supervisée** trouve 95 % des anomalies, avec 7,5 % de cartes normales en alarme.

Le bilan complet, problème par problème, est au chapitre 15. Les rapports chiffrés sont dans `results/rapport_partie1.md` et `results/rapport_partie2.md`.

---

## Le plan

| Chapitre | Sujet |
|---|---|
| 1 | Le problème, votre première tentative, ses 5 problèmes et les hypothèses à tester |
| 2 à 5 | Les bases : l'image, les réseaux convolutifs, la détection avec YOLO, les métriques |
| 6 et 7 | Les données : audit, pièges, taxonomie, nettoyage |
| 8 | Échelle et tuilage : la réponse aux problèmes (1) et (4) |
| 9 | Entraînement et ablations : ce qui aide vraiment |
| 10 | Erreurs, généralisation et adaptation : la réponse au problème (3) |
| 11 | Inférence en production : fusion des tuiles, seuils, ONNX, démo |
| 12 à 14 | Partie 2 : anomalies, supervisé, référence, puis leur combinaison |
| 15 | Bilan des 5 problèmes et leçons |
| 16 et 17 | Glossaire et guide du code |

---

## Les conventions

- **Expériences** : `E000` (votre première tentative reproduite), `E001`–`E039` (Partie 1), `E050` (référence sur cartes nues), `E100`–`E120` (Partie 2). Chaque expérience a son dossier `results/experiments/<ID>_<nom>/`, avec sa configuration, son entraînement, ses prédictions et ses évaluations.
- **Décisions** : chaque choix est justifié dans `JOURNAL.md`, avec un identifiant (D = décision, O = observation, P = problème). Le cours les cite entre parenthèses.
- **Symboles** : ✅ une hypothèse confirmée par une expérience, ⚠ une hypothèse contredite, ou un résultat à prendre avec précaution.
- **Les chiffres** sont toujours mesurés sur des données que le modèle n'a pas vues pendant son entraînement ni ses réglages. Ils sont donnés par source, par taille de défaut et par classe quand c'est utile. Un chiffre global seul cache presque toujours quelque chose.
- **Vocabulaire des résultats** :
  - « trouvés, bonne boîte » = rappel à IoU ≥ 0,5 ;
  - « à peu près au bon endroit » = rappel à IoU ≥ 0,1 ;
  - « alarmes justes » = précision.

  Ces termes sont expliqués au chapitre 5.

---

## Une correction importante, à connaître avant de lire

Le 11 novembre, nous avons découvert un bogue dans **notre** code de fusion des détections entre tuiles (chapitre 11). Il transformait certaines bonnes détections en boîtes géantes. Tous les chiffres du cours ont été recalculés après correction.

Les conclusions sont restées les mêmes, sauf deux :
- RT-DETR ne « s'effondre » pas ;
- les « boîtes lâches » de DsPCBSD+ venaient surtout de nous, pas des annotations.

L'histoire de ce bogue est l'une des leçons du cours (chapitres 10, 11 et 15).

## Lien avec la suite
Chapitre 1 : le problème, et ce que votre première tentative a montré.
