"""Generate the Kaggle versions of the GPU notebooks (Colab had no free GPU on 1-2 December 2026).

  kaggle/K01_composants.ipynb   components: C04 = C02 with YOLO11m (bigger model, the only change), then C03
                                (21 original classes); each is evaluated as soon as it is trained, the best on
                                VALIDATION is exported (installed on the PC only if it beats C02 on validation)
  kaggle/K02_efficientad.ipynb  EfficientAD-S on VisA pcb1-pcb4 (same code as colab/NB11b)
  kaggle/K03_composants_noms.ipynb  step B1 (03/12): C05 = the C04 recipe on labels whose resistor names are fixed

Differences with Colab: no Google Drive and no browser download; data and code go to /tmp, results to
/kaggle/working (kept by Kaggle and downloadable from the notebook's "Output" tab). Run on Kaggle with
"Save Version -> Save & Run All (Commit)": it runs in the background, the browser can be closed.

Run: ./.venv/Scripts/python.exe -I scripts/plat_32_make_kaggle.py
"""
from __future__ import annotations

import importlib.util
import json

from pcbdet.common.paths import ROOT

OUT = ROOT / "kaggle"
META = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True}}

SETTINGS = """
**Réglages Kaggle (panneau de droite, « Session options ») avant de lancer :**
* **Accelerator : GPU T4 x2** (pas P100 : les versions récentes de PyTorch ne gèrent plus ce GPU) ;
* **Internet : On** (il faut un compte Kaggle avec téléphone vérifié) ;
* puis **Save Version → Save & Run All (Commit)** : le calcul tourne en arrière-plan, on peut fermer le navigateur.
  À la fin, les résultats sont dans l'onglet **Output** de la version (fichier zip à télécharger).
"""


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def src(c: dict) -> str:
    return "".join(c["source"])


def with_src(c: dict, s: str) -> dict:
    return dict(c, source=s.splitlines(True))


def components() -> dict:
    p11 = _load("plat11", "plat_11_make_colab_components.py")
    md, code = p11.md, p11.code
    # C02 reference (the model installed when K01 was made), not whatever is installed now
    c02 = json.loads((ROOT / "reports/platform/components_training/evaluation.json").read_text(encoding="utf-8"))["C02_y11s_1280_merged"]
    c02_val, c02_map = c02["val_counting"]["total_rel_error"], c02["val_map50"]
    cells = []
    for c in p11.CELLS:
        s = src(c)
        if c["cell_type"] == "markdown" and s.startswith("# NB10"):
            c = md(f"""
# K01 — Détecteur de composants : C04 (YOLO11m) et C03 (21 classes), version Kaggle

Même jeu (RF100 « printed-circuit-board », reconstruit ici depuis Hugging Face), même code d'évaluation que les
expériences C01 / C02 faites sur Colab. Le modèle installé sur la plateforme est **C02** (YOLO11s, 1 280 px, classes
fusionnées) : erreur de comptage en validation **{c02_val:.3f}**, mAP50 validation **{c02_map:.3f}**.
* **C04** = C02 avec un modèle plus gros (**YOLO11m**), seule différence ; ≈ 2 à 3 h sur un T4.
* **C03** = C02 avec les 21 classes d'origine (effet de la fusion) ; ≈ 1 h.
Chaque modèle est évalué dès qu'il est entraîné ; le meilleur **en validation** est exporté en ONNX. Il ne remplacera
C02 sur le PC que s'il fait mieux que C02 en validation.
{SETTINGS}""")
        elif c["cell_type"] == "markdown" and s.startswith("## 1. GPU"):
            c = md("## 1. GPU\nLa cellule doit afficher une carte NVIDIA (Tesla T4).")
        elif c["cell_type"] == "markdown" and s.startswith("## 3. Drive"):
            c = md("## 3. Données\nLe jeu est **reconstruit ici** avec le même script que sur le PC "
                   "(`scripts/plat_10_components_data.py`, copié ci-dessous) depuis Hugging Face (≈ 67 Mo). Deux contrôles "
                   "prouvent que c'est **le même jeu** : les SHA-256 des fichiers source et une empreinte de toutes les "
                   "étiquettes, calculées sur le PC.")
        elif c["cell_type"] == "code" and "drive.mount" in s:
            head, tail = s.split("os.makedirs(DRIVE, exist_ok=True)", 1)
            tail = tail.replace("    if os.path.exists(DRIVE + '/data_components.zip'):\n"
                                "        zipfile.ZipFile(DRIVE + '/data_components.zip').extractall('/content/data')\n"
                                "    else:\n", "    if True:\n")
            tail = tail.replace("        shutil.copy('/content/data/data_components.zip', DRIVE + '/data_components.zip')\n", "")
            s = ("import os, sys, subprocess, zipfile, shutil, glob, json, hashlib, pathlib, yaml\nimport numpy as np\n"
                 "DRIVE = '/kaggle/working'          # kept by Kaggle (onglet Output)\n"
                 "os.makedirs(DRIVE, exist_ok=True)" + tail)
            c = with_src(c, s)
        elif c["cell_type"] == "code" and "EXPS = {" in s:
            s = s.replace("""    'C01_y11s_640_merged':   dict(data=DST + '/data.yaml', imgsz=640,  batch=16),
    'C02_y11s_1280_merged':  dict(data=DST + '/data.yaml', imgsz=1280, batch=8),
    'C03_y11s_1280_orig21':  dict(data=SRC + '/data_abs.yaml', imgsz=1280, batch=8),
""", """    # C02 (installed): YOLO11s, 1280 px, merged classes, batch 8. One change each:
    'C04_y11m_1280_merged':  dict(data=DST + '/data.yaml', imgsz=1280, batch=4, model='yolo11m.pt'),
    'C03_y11s_1280_orig21':  dict(data=SRC + '/data_abs.yaml', imgsz=1280, batch=8),
""")
            s = s.replace("YOLO('yolo11s.pt').train(", "YOLO(e.get('model', 'yolo11s.pt')).train(")
            c = with_src(c, s)
        elif c["cell_type"] == "code" and s.strip() in ("train('C01_y11s_640_merged')", "train('C02_y11s_1280_merged')",
                                                       "train('C03_y11s_1280_orig21')"):
            continue
        elif c["cell_type"] == "markdown" and s.startswith("### Facultatif"):
            continue
        elif c["cell_type"] == "code" and s.lstrip().startswith("best = min(RESULTS"):
            s = s.replace("best = min(RESULTS, key=lambda k: RESULTS[k]['val_counting']['total_rel_error'])\n",
                          f"C02_VAL = {c02_val!r}  # validation counting error of the installed C02\n"
                          "best = min(RESULTS, key=lambda k: RESULTS[k]['val_counting']['total_rel_error'])\n"
                          "BEATS_C02 = RESULTS[best]['val_counting']['total_rel_error'] < C02_VAL\n"
                          "print({k: round(v['val_counting']['total_rel_error'], 4) for k, v in RESULTS.items()}, 'C02 :', round(C02_VAL, 4))\n"
                          "print('meilleur en validation :', best, '| meilleur que C02 :', BEATS_C02)\n")
            s = s.replace("'source': best,", "'source': best, 'beats_C02_on_val': bool(BEATS_C02), 'C02_val_counting': C02_VAL,")
            s = s.replace("from google.colab import files\n", "")
            s = s.replace("files.download(DRIVE + '/retours/components_result.zip')  # also saved by the browser in Downloads", "").rstrip() + "\n"
            s = s.replace("print('À récupérer :', DRIVE + '/retours/components_result.zip')",
                          "print('À récupérer dans l\\'onglet Output :', DRIVE + '/retours/components_result.zip')")
            c = with_src(c, s)
        if c["cell_type"] == "code":
            c = with_src(c, src(c).replace("/content/", "/tmp/"))
        cells.append(c)
    # order: C04 (most likely gain) -> evaluate + export; then C03 -> evaluate + export (keeps the best on validation)
    i_eval = next(i for i, c in enumerate(cells) if c["cell_type"] == "markdown" and src(c).startswith("## 6. Évaluation"))
    eval_md, eval_code, exp_md, exp_code = cells[i_eval:i_eval + 4]
    cells = cells[:i_eval] + [
        md("### C04 : YOLO11m (≈ 2 à 3 h)"), code("train('C04_y11m_1280_merged')"),
        eval_md, eval_code, exp_md, exp_code,
        md("### C03 : 21 classes d'origine (≈ 1 h)\nPuis nouvelle évaluation et nouvel export : le zip garde le meilleur "
           "modèle **en validation** parmi C04 et C03."),
        code("train('C03_y11s_1280_orig21')"), eval_code, exp_code,
        md("## Fin\nTéléchargez `retours/components_result.zip` depuis l'onglet **Output** de la version, et donnez-le à Claude."),
    ] + cells[i_eval + 4:]
    return {"cells": cells, "metadata": META, "nbformat": 4, "nbformat_minor": 4}


RN_FIX = """
# Step B1 (docs/PLATEFORME.md § 9.7b): on some RF100 images EVERY resistor is named "Resistor Network" (same boxes,
# other name in the duplicate copy of the same picture; boxes of 4-9 px like resistors, real networks are 13-20 px).
# Rule (scripts/plat_33_components_diagnosis.py, fix_rn): an image with >= 20 "Resistor Network" boxes that outnumber
# its resistors -> those boxes become "Resistor". Applied to every split (validation chooses the best epoch).
RN, RES = merged.index('Resistor Network'), merged.index('Resistor')
FIXED = {}
for split in ['train', 'validation', 'test']:
    n_img = n_box = 0
    for f in glob.glob(f'{DST}/labels/{split}/*.txt'):
        rows = [l.split() for l in open(f).read().splitlines() if l.strip()]
        n_rn = sum(int(r[0]) == RN for r in rows); n_r = sum(int(r[0]) == RES for r in rows)
        if n_rn >= 20 and n_rn > n_r:
            rows = [[str(RES)] + r[1:] if int(r[0]) == RN else r for r in rows]
            open(f, 'w').write('\\n'.join(' '.join(r) for r in rows))
            n_img += 1; n_box += n_rn
    FIXED[split] = (n_img, n_box)
for p in glob.glob(DST + '/labels/*.cache'):
    os.remove(p)
print('noms corrigés (images, boîtes) :', FIXED)   # expected on the PC: train (51, 3095)
"""


def components_names() -> dict:
    """K03 = step B1: the C04 recipe (YOLO11m, 1280 px, merged classes, batch 4) on labels whose resistor names are fixed."""
    md = _load("plat11", "plat_11_make_colab_components.py").md
    nb = components()
    cells, out = nb["cells"], []
    for c in cells:
        s = src(c)
        if c["cell_type"] == "markdown" and s.lstrip().startswith("# K01"):
            c = md("""
# K03 — Détecteur de composants C05 : C04 réentraîné sur des étiquettes corrigées (étape B1), version Kaggle

Diagnostic (docs/PLATEFORME.md § 9.7b) : sur certaines images de RF100, **toutes** les résistances sont nommées
« Resistor Network » (86 % des « réseaux » du train). C04 a appris cette erreur. **C05** = exactement la recette de C04
(YOLO11m, 1 280 px, classes fusionnées, lot de 4), seule différence : ces noms sont corrigés. La comparaison avec C04 se
fait ensuite sur le PC, avec le jeu d'évaluation propre (une copie par carte, noms corrigés).
""" + SETTINGS)
        elif c["cell_type"] == "code" and "yaml.safe_dump({'path': DST" in s:
            c = with_src(c, s.rstrip() + "\n" + RN_FIX)
        elif c["cell_type"] == "code" and "EXPS = {" in s:
            s = s.replace("    'C04_y11m_1280_merged':  dict(data=DST + '/data.yaml', imgsz=1280, batch=4, model='yolo11m.pt'),\n"
                          "    'C03_y11s_1280_orig21':  dict(data=SRC + '/data_abs.yaml', imgsz=1280, batch=8),\n",
                          "    'C05_y11m_1280_names':   dict(data=DST + '/data.yaml', imgsz=1280, batch=4, model='yolo11m.pt'),\n")
            s = s.replace("    # C02 (installed): YOLO11s, 1280 px, merged classes, batch 8. One change each:\n",
                          "    # C05 = the C04 recipe; only change: resistor names fixed in the labels\n")
            assert "C05_y11m_1280_names" in s and "C02" not in s
            c = with_src(c, s)
        elif s.strip() == "train('C04_y11m_1280_merged')":
            c = with_src(c, "train('C05_y11m_1280_names')")
        elif c["cell_type"] == "markdown" and s.startswith("### C04"):
            c = md("### C05 : recette de C04, noms corrigés (≈ 1 h 30)")
        elif c["cell_type"] == "markdown" and s.startswith("### C03"):
            break                                  # no C03 here: evaluation + export follow C05 directly
        elif c["cell_type"] == "code" and "beats_C02_on_val" in s:
            s = s.replace("'beats_C02_on_val': bool(BEATS_C02), 'C02_val_counting': C02_VAL,",
                          "'labels': 'resistor names fixed (step B1, plat_33 rule)',")
            head = s.index("C02_VAL = "); tail = s.index("print('modèle retenu (validation) :', best)")
            s = s[:head] + ("best = min(RESULTS, key=lambda k: RESULTS[k]['val_counting']['total_rel_error'])\n"
                            "# validation labels are corrected here: the comparison with C04 is done on the PC (clean evaluation set)\n") + s[tail:]
            assert "C02" not in s
            c = with_src(c, s)
        out.append(c)
    out.append(md("## Fin\nTéléchargez `retours/components_result.zip` depuis l'onglet **Output** de la version, et donnez-le à Claude."))
    return {"cells": out, "metadata": META, "nbformat": 4, "nbformat_minor": 4}


def efficientad() -> dict:
    p22 = _load("plat22", "plat_22_make_colab_pcba.py")
    nb = json.loads((ROOT / "colab/NB11b_efficientad.ipynb").read_text(encoding="utf-8"))
    cells = []
    for c in nb["cells"]:
        s = src(c)
        if c["cell_type"] == "markdown" and s.startswith("# NB11b"):
            c = p22.md(f"""
# K02 — EfficientAD-S seul (VisA pcb1–pcb4), version Kaggle

PatchCore et PaDiM sont déjà faits (Colab NB11). Ce notebook n'exécute qu'**EfficientAD-S** (anomalib), ≈ 20 min par
produit sur un T4, avec le même code que `colab/NB11b_efficientad.ipynb`. Les résultats sont enregistrés **après chaque
produit** dans `/kaggle/working/out2/` (onglet **Output**), puis regroupés dans `pcba_efficientad.zip`.
{SETTINGS}""")
        elif c["cell_type"] == "code" and s.startswith("CODE_B64"):
            c = with_src(c, f"CODE_B64 = {p22.code_zip_b64()!r}")
        elif c["cell_type"] == "code":
            s = s.replace("/content/out2", "/kaggle/working/out2").replace("/content/pcba_efficientad", "/kaggle/working/pcba_efficientad")
            s = s.replace("--steps 8000", "--steps 8000 --work /tmp")
            # Kaggle "GPU T4 x2": Lightning would start 2 DDP processes that download the same weights at once
            # (FileNotFoundError on the zip, 02/12) and change the protocol; one GPU, like Colab.
            s = s.replace("PYTHONPATH=src python", "CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python")
            s = s.replace("from google.colab import files\n", "").replace("files.download('/kaggle/working/pcba_efficientad.zip')",
                                                                         "print('À récupérer dans l\\'onglet Output : pcba_efficientad.zip')")
            c = with_src(c, s.replace("/content/", "/tmp/"))
        cells.append(c)
    return {"cells": cells, "metadata": META, "nbformat": 4, "nbformat_minor": 4}


def main() -> None:
    OUT.mkdir(exist_ok=True)
    for name, nb in (("K01_composants.ipynb", components()), ("K02_efficientad.ipynb", efficientad()),
                     ("K03_composants_noms.ipynb", components_names())):
        p = OUT / name
        p.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
        print("->", p, f"{p.stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
