%title Cours — PCB Intelligence
%subtitle Comprendre tout le projet, du premier détecteur à la plateforme d'inspection, avec des mots simples
%meta Cours complet · version du 29 novembre 2026 · branche « platform » · tous les chiffres viennent des fichiers du dépôt

# Avant de commencer

## À quoi sert ce cours

Ce cours raconte **tout le projet**, dans l'ordre où il s'est fait : la première tentative, les problèmes trouvés,
le détecteur de défauts des cartes nues (partie 1), l'étude des cartes assemblées (partie 2), puis la plateforme
« PCB Intelligence » construite fin novembre, jusqu'aux toutes dernières mesures du 28 novembre.

Le but n'est pas de vous faire apprendre des formules. Le but est que vous puissiez **expliquer chaque choix** :
ce qu'on a fait, **pourquoi** on l'a fait, **comment** on a vérifié que ça marchait, et **ce qui ne marche pas encore**.

On ne suppose aucune connaissance en intelligence artificielle. Chaque mot technique est expliqué la première fois
qu'il apparaît, et il est repris dans le glossaire à la fin.

:::objectif
À la fin de ce cours, vous saurez :
- expliquer ce qu'est un défaut de circuit imprimé et pourquoi on veut le trouver automatiquement ;
- expliquer comment une machine « apprend à voir », avec des mots simples ;
- lire les chiffres du projet (rappel, fausses alarmes, AUROC…) et dire s'ils sont bons ou pas ;
- raconter les grandes décisions du projet et la raison de chacune ;
- décrire chaque module de la plateforme, ce qu'il fait, et ses limites ;
- comprendre l'histoire du « redressement » des photos, la dernière partie du travail ;
- relancer la plateforme et vérifier vous-même les résultats.
:::

## Comment lire ce cours

Chaque chapitre suit le même plan :

- une **image simple** (encadré orange) : l'idée expliquée avec un exemple de la vie de tous les jours ;
- l'**explication** : comment ça marche vraiment, avec les vrais chiffres du projet ;
- un encadré **À retenir** (vert) : les 3 ou 4 phrases à garder en tête ;
- parfois un encadré **Attention** : un piège dans lequel il est facile de tomber ;
- des **questions** pour vérifier que vous avez compris. Les réponses sont à la fin du cours.

Si vous êtes pressé, lisez seulement les encadrés : vous aurez déjà une bonne vue d'ensemble.

:::attention
**Une règle du projet que vous retrouverez partout : aucun chiffre n'est inventé.** Chaque résultat de ce cours a été
mesuré par un script du dépôt, sur des données que le modèle **n'avait jamais vues**. Quand quelque chose n'a pas été
mesuré, le cours le dit clairement (« non mesuré »).
:::

## Toute l'histoire en une page

Voici le projet en résumé. Chaque ligne correspond à une partie du cours.

| Quand | Ce qui s'est passé | Partie du cours |
|---|---|---|
| Avant le 8 novembre | Première tentative : un petit modèle YOLO entraîné sur un seul jeu de photos. Il marche mal : 5 problèmes. | Partie A |
| 8 → 12 novembre | **Partie 1** : un vrai détecteur de défauts de cartes nues. Données nettoyées, photos découpées en tuiles, 40 expériences comparées. Modèle final **E013** : 85 % des défauts trouvés sur des cartes jamais vues. | Partie B |
| 8 → 12 novembre | **Partie 2** : cartes assemblées. Trois méthodes comparées puis combinées : 95 % des anomalies trouvées. | Partie C |
| 27 novembre | Nouveau PC **sans carte graphique**. Construction de la **plateforme** : site web local, historique, rapports PDF, identification de carte, composants, BOM, assistant. | Partie D |
| 27 novembre (nuit) | Modules ajoutés : anomalies de cartes assemblées (PatchCore), mode haut rappel, Gerber et lecture des marquages (expérimentaux). | Partie D |
| 28 novembre | Problème découvert : une photo **tournée** n'est plus reconnue. Solution : le **redressement**. Puis le vrai test sur 396 photos jamais vues, et un essai de correction non retenu. | Partie E |
| 29 novembre | Bilan, limites honnêtes et suite du travail. | Partie F |

>> Première tentative (5 problèmes) | Partie 1 : cartes nues (E013) | Partie 2 : cartes assemblées | Plateforme PCB Intelligence | Redressement des photos

## Le matériel utilisé

Le projet a connu **deux machines**, et cela explique beaucoup de choix.

| Période | Machine | Conséquence |
|---|---|---|
| 8 → 12 novembre | PC avec une carte graphique NVIDIA RTX 4060 Ti (8 Go), Ryzen 7, 32 Go de mémoire | Les modèles ont été entraînés sur place, la nuit. |
| Depuis le 27 novembre | PC portable Ryzen 3 3200U : 2 cœurs, 10 Go de mémoire, **pas de carte graphique NVIDIA** | Impossible d'entraîner un modèle sur place. Tout entraînement passe par **Google Colab** (des ordinateurs puissants prêtés gratuitement dans le navigateur). Sur le PC, les modèles tournent seulement en mode « lecture » (inférence), au format **ONNX**, sur le processeur. |

:::mots
- **Carte graphique (GPU)** : une puce faite pour faire énormément de petits calculs en même temps. Entraîner un réseau de neurones sans GPU prend des jours au lieu d'heures.
- **Processeur (CPU)** : la puce principale de l'ordinateur. Plus lente pour l'IA, mais suffisante pour *utiliser* un modèle déjà entraîné.
- **Entraîner un modèle** : lui montrer des milliers d'exemples pour qu'il apprenne. C'est long et gourmand.
- **Inférence** : utiliser un modèle déjà entraîné sur une nouvelle image. C'est rapide.
- **Google Colab** : un service de Google qui prête un ordinateur avec GPU, dans le navigateur, avec un quota gratuit limité.
- **ONNX** : un format de fichier standard pour enregistrer un modèle, qu'on peut faire tourner sans les gros logiciels d'entraînement.
:::

## Où sont les choses dans le dépôt

Vous n'avez pas besoin de lire le code pour suivre ce cours. Mais si vous voulez vérifier un chiffre, voici où regarder.

| Dossier ou fichier | Ce qu'il contient |
|---|---|
| `reports/rapport_partie1.md`, `reports/rapport_partie2.md` | Les rapports chiffrés des parties 1 et 2. |
| `docs/PLATEFORME.md` | Le « document vivant » de la plateforme : décisions, résultats, limites. |
| `docs/guide/GUIDE_TP_PCB_Intelligence.pdf` | Le guide de TP pour **refaire** tout le projet, commande par commande. |
| `cours/` | Le premier cours (parties 1 et 2), plus technique, chapitre par chapitre. |
| `JOURNAL.md` | Le journal de bord : chaque décision (D…), observation (O…), problème (P…) et expérience (E…). |
| `samples/` | Un fichier de test par module, avec le résultat attendu. |
| `app/` | Le serveur et la page web de la plateforme. |
| `src/pcbdet/` | Le code Python (données, entraînement, inférence, modules de la plateforme). |
| `colab/` | Les carnets Google Colab qui ont servi à entraîner les modèles. |
| `models/` | Les modèles entraînés, prêts à l'emploi. |
