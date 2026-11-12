# Chapitre 8 — L'échelle et le tuilage : la réponse aux problèmes (1) et (4)

> **D'où l'on vient.** L'audit (chapitre 6) a montré que les défauts ont des tailles très différentes selon les sources : ~10–20 px dans DsPCBSD+, ~66 px dans PKU, à leur résolution d'origine. Les photos PKU font ~3 000 px de large. Or YOLO, par défaut, **réduit toute image à 640 px**. Ce chapitre explique comment nous montrons les défauts au modèle à la **bonne taille**, quelle que soit la taille de l'image, et ce que les expériences disent de votre hypothèse d'« effondrement de résolution ».

---

## 8.1 Ce que fait YOLO par défaut, et pourquoi la taille de l'image change tout

### Pour un enfant de 10 ans
Imagine qu'on te donne toujours ta photo dans un cadre de la même taille. Une photo de toute la carte, on la rétrécit beaucoup pour qu'elle rentre : les défauts deviennent des miettes. Une photo d'un petit bout de carte, on la rétrécit peu : les défauts restent gros. Le même défaut paraît donc minuscule ou énorme selon la photo qu'on te donne, et tu le reconnais un jour mais pas le lendemain.

### Pour un adulte de 25 ans
Ultralytics redimensionne chaque image pour que son grand côté vaille `imgsz` = 640 px. Le facteur appliqué vaut donc 640 ÷ (taille de l'image) :

| Image donnée au modèle | Facteur | Un défaut de 60 px devient |
|---|---|---|
| Photo PKU entière (3 000 px) | 0,21 | 13 px |
| Recadrage de 1 500 px | 0,43 | 26 px |
| Recadrage de 640 px | 1,0 | 60 px |

Le modèle a appris à voir les défauts à **une** taille apparente, celle de ses images d'entraînement. Si on lui donne une image de taille différente, ou si on change `imgsz` à l'inférence, les défauts n'ont plus la taille qu'il connaît. C'est l'explication mécanique de votre problème (1). Et quand le facteur est petit, les défauts tombent à quelques pixels, ce qui correspond au problème (4).

**On l'a vérifié** (`scripts/p1_06_resolution_study.py`, cartes PKU de test, 2 modèles YOLO11n de même taille) :
- **E000** reproduit votre première tentative : photo entière réduite à 640 px.
- **E000b** utilise des tuiles de 640 px sur la photo réduite de moitié.

![Étude de résolution](figures/fig07_resolution_study.png)

**A. Changer la taille d'entrée du modèle « photo entière ».** Son rappel (bonne boîte) passe de 0,875 à 640 px, sa taille d'entraînement, à 0,76 à 960 px, 0,54 à 1 280 px, 0,23 à 1 920 px et 0,06 à 2 560 px. On donne **plus** de pixels au modèle, et il trouve **moins** de défauts, parce qu'ils n'ont plus la taille qu'il a apprise. Le modèle tuilé fait pareil si on change son facteur d'échelle : 0,92 à ×0,5, sa valeur d'entraînement, mais 0,75 à ×0,25 et 0,42 à ×1.

**B. Les mêmes défauts dans des images plus ou moins grandes.** On recadre la photo autour des défauts à différentes tailles et on compte les défauts trouvés avec une bonne boîte :

| Taille de l'image donnée | Photo entière → 640 px (1re tentative) | Tuiles à échelle fixe |
|---|---|---|
| 640 px | **0,007** | 0,91 |
| 1 024 px | 0,34 | 0,92 |
| 1 536 px | 0,73 | 0,90 |
| 2 048 px | 0,87 | 0,90 |
| photo entière (≈ 3 000 px) | 0,88 | 0,92 |

C'est la démonstration de votre problème (1). Avec la première tentative, un petit recadrage voit ses défauts **agrandis** par le passage à 640 px, et ils disparaissent presque tous. Le pipeline tuilé, lui, donne le même résultat quelle que soit la taille de l'image.

**Nuance.** Sur les photos PKU entières, la 1re tentative ne perd presque rien (0,88 contre 0,92), parce que les défauts de PKU sont gros et le restent même réduits d'un facteur 5. La cause principale du problème (1) est donc le **changement d'échelle entre l'entraînement et l'utilisation**, plus que la perte de détails. Le tuilage à échelle fixe règle les deux.

---

## 8.2 Normaliser l'échelle : la « taille apparente des défauts » plutôt que les px/mm

### Pour un enfant de 10 ans
On veut que le défaut ait toujours à peu près la même taille dans le cadre. Pour une photo prise de loin, on agrandit ; pour une photo prise de près, on rétrécit, juste ce qu'il faut.

### Pour un adulte de 25 ans
L'idée initiale était de ramener toutes les sources au même nombre de **pixels par millimètre**. ⚠ **L'audit l'a contredite.** Les défauts n'ont pas la même taille physique d'une source à l'autre : ~0,2–0,4 mm pour DsPCBSD+ (carte industrielle fine), ~2–3 mm pour PKU (défauts synthétiques grossiers), ~1,4 mm pour PCB-Defect (carte artisanale). Aucun px/mm commun ne convient :
- à ≈ 60 px/mm (assez pour DsPCBSD+), les photos PKU devraient être agrandies jusqu'à 8 000 px de large, avec des défauts de plus de 150 px ;
- à ≈ 25 px/mm (assez pour PKU), les défauts de DsPCBSD+ tomberaient à 4–8 px, sous le seuil de visibilité de YOLO.

Nous avons donc normalisé la **taille apparente** : un facteur d'échelle par source, choisi pour que la taille médiane des défauts soit d'environ 30 px. C'est la plage où les grilles P3 et P4 de YOLO sont les plus efficaces (`configs/data_p1.yaml`) :

| Source | Facteur | Médiane avant → après | Remarque |
|---|---|---|---|
| DsPCBSD+ | × 1,416 | 20 → 28 px | 226 px → 320 px, ce qui permet des collages 2 × 2 dans une tuile de 640 |
| PKU | × 0,5 | 65 → 32 px | photos de ~3 000 px → ~1 500 px |
| DeepPCB | × 1,0 | 34 px | déjà en 640 × 640 |

Après cette normalisation, un point remarquable apparaît : les **pistes** ont à peu près la même largeur apparente dans toutes les sources, environ 8,5 à 15 px. La taille des défauts suit mieux la **géométrie des conducteurs** que les millimètres. C'est ce qui permet d'estimer l'échelle d'une carte **inconnue** : on mesure la largeur dominante de ses pistes et on la ramène à ~12 px (`src/pcbdet/infer/autoscale.py`, chapitre 11).

### Quand / Pourquoi / Comment
- **Quand ?** Une fois par source pour l'entraînement. Puis pour chaque nouvelle station d'inspection, ou chaque nouvelle carte, à l'inférence.
- **Pourquoi ?** Un détecteur a une plage de tailles où il excelle. Le rôle de la normalisation est d'y amener chaque défaut.
- **Comment ?** `tiling.resize(img, facteur)` (interpolation AREA pour réduire, LINEAR pour agrandir), appliqué avant le découpage en tuiles.

---

## 8.3 Le tuilage avec chevauchement

### Pour un enfant de 10 ans
Au lieu de rétrécir toute la grande photo pour qu'elle rentre dans le cadre, on la découpe en carrés qui rentrent **sans** être rétrécis. On regarde les carrés un par un, puis on recolle les résultats. Les carrés se chevauchent un peu, pour qu'un défaut coupé en deux sur un bord soit entier dans le carré d'à côté.

### Pour un adulte de 25 ans
Après la mise à l'échelle, l'image est découpée en **tuiles de 640 × 640 px** avec **20 % de chevauchement**, soit 128 px communs entre voisines (`src/pcbdet/data/tiling.py`). La dernière tuile de chaque ligne est collée au bord, pour ne jamais oublier une bande de l'image. Une photo PKU (× 0,5 ≈ 1 500 × 1 200 px) donne 6 à 9 tuiles.

Trois détails comptent :
1. **Les défauts coupés par un bord.** Si au moins 40 % de la boîte est visible dans la tuile, on la garde, rognée. Sinon, on **peint le fragment en gris** : il n'est ni un exemple de défaut, trop partiel, ni un exemple de « fond », ce qui serait faux. Le chevauchement garantit que ce défaut apparaît entier dans une tuile voisine.
2. **Les petites images (DsPCBSD+, 226 px).** Laisser YOLO les agrandir à 640 px aurait changé leur échelle (× 2,8 au lieu de × 1,416). Nous les mettons à l'échelle à 320 px, puis nous en **collons 4** dans une tuile de 640 (un *collage*).
3. **Les tuiles sans défaut (« négatifs »).** Le découpage produit naturellement beaucoup de tuiles sans défaut. Elles apprennent au modèle ce qui **n'est pas** un défaut : pastilles, sérigraphie, reflets. C'est l'objet de votre hypothèse (5). Nous n'en avons que 1 965, issues de PKU et DeepPCB : DsPCBSD+ n'en a aucune, ses auteurs ont retiré les images sans défaut. La baseline en utilise 15 %, et l'ablation compare 0 %, 15 % et toutes (≈ 27 %).

![Découpage d'une carte PKU en tuiles](figures/fig04_tiling_grid.png)

*Figure 8.1 — Une carte PKU de test (photo × 0,5) découpée en tuiles de 640 px qui se chevauchent de 20 %. Les cadres rouges sont les défauts annotés. Chacun est entier dans au moins une tuile.*

### Quand / Pourquoi / Comment
- **Quand ?** Dès que les images sont plus grandes que l'entrée du réseau et que les objets sont petits. C'est le cas en inspection de PCB.
- **Pourquoi ?** La résolution est conservée, et la taille apparente des défauts **ne dépend plus de la taille de l'image** : c'est la solution de fond au problème (1).
- **Comment ?** À l'entraînement : `scripts/p1_03_prepare_dataset.py` exporte 7 234 tuiles d'entraînement. À l'inférence : le prédicteur par tuiles (chapitre 11) refait exactement le même découpage, puis recolle les détections.

---

## Lien avec la suite
Les données sont prêtes, à la bonne échelle, en tuiles, avec des négatifs, et sans fuite. On peut maintenant entraîner la **baseline** (YOLO11s sur tuiles), puis tester **une variable à la fois** ce qui l'améliore vraiment : taille du modèle, tête P2, YOLO26, augmentations, négatifs, RT-DETR. Chapitre 9.
