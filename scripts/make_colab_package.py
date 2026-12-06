"""Build everything needed to run ALL the remaining GPU work on Google Colab.

Output folder notebooks/colab/ :
  pcb_code.zip        code + configs + VisA records (small)
  data_p1_tiles.zip   Part 1 tiles (data/processed/p1_tiles_v1)
  data_p2.zip         Part 2 sets (p2_visa_seg, p2_spots, p2_solder_cls)
  NB01..NB07 *.ipynb  one notebook per group of experiments (each fits in one Colab session,
                      results are written straight to Google Drive, interrupted runs resume)
  LISEZMOI.md         instructions (French)
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

from pcbdet.common.paths import ROOT

OUT = ROOT / "notebooks" / "colab"
DRIVE = "/content/drive/MyDrive/pcb-detection"

NOTEBOOKS = [
    ("NB01_P1_baseline_et_graines", "Partie 1 — baseline YOLO11s (E001) et ses deux répétitions (graines 43, 44) pour mesurer le bruit",
     ["E001_baseline_yolo11s", "E010_baseline_seed43", "E011_baseline_seed44"], ["data_p1_tiles.zip"], "≈ 4 h"),
    ("NB02_P1_ablations_modele", "Partie 1 — ablations : YOLO11n (taille), YOLO26s (génération), tête P2",
     ["E002_size_yolo11n", "E004_arch_yolo26s", "E005_p2_yolo11s"], ["data_p1_tiles.zip"], "≈ 4 h"),
    ("NB03_P1_ablations_donnees", "Partie 1 — ablations : augmentations photométriques, 0 % de négatifs, tous les négatifs",
     ["E006_photometric_yolo11s", "E007_neg00_yolo11s", "E008_negall_yolo11s"], ["data_p1_tiles.zip"], "≈ 4 h"),
    ("NB04_P1_leave_one_source_out", "Partie 1 — généralisation : entraîner sans DsPCBSD+, sans PKU, sans DeepPCB",
     ["E020_loso_wo_dspcbsd", "E021_loso_wo_pku", "E022_loso_wo_deeppcb"], ["data_p1_tiles.zip"], "≈ 3 h"),
    ("NB05_P1_gros_modeles", "Partie 1 — ablations lourdes : YOLO11m et RT-DETR-l",
     ["E003_size_yolo11m", "E009_rtdetr_l"], ["data_p1_tiles.zip"], "≈ 5 h"),
    ("NB06_P2_supervise", "Partie 2 — supervisé : segmentation des anomalies VisA (E110), localisation des joints de soudure (E111), classification des joints (E112)",
     ["E110_visa_seg_yolo11s", "E111_spots_yolo11s", "E112_solder_cls_yolo11s"], ["data_p2.zip"], "≈ 3 h"),
]


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.strip("\n").splitlines(True)}


def setup_cells(data_zips: list[str]) -> list[dict]:
    return [
        md("## 1. Vérifier le GPU\nMenu **Exécution → Modifier le type d'exécution → GPU (T4)**, puis exécutez la cellule. Elle doit afficher une carte NVIDIA."),
        code("!nvidia-smi"),
        md("## 2. Connecter Google Drive\nLes archives `pcb_code.zip`, `data_p1_tiles.zip`, `data_p2.zip` doivent être dans **Mon Drive / pcb-detection/**. Les résultats y sont écrits au fur et à mesure (dossier `experiments/` du Drive)."),
        code(f"from google.colab import drive\ndrive.mount('/content/drive')\nDRIVE = '{DRIVE}'\nimport os\nassert os.path.exists(DRIVE + '/pcb_code.zip'), 'pcb_code.zip introuvable dans ' + DRIVE"),
        md("## 3. Installer le projet (≈ 2–4 min)\nLe code et les données sont copiés sur le disque local de Colab (rapide), les résultats restent sur Drive."),
        code(
            "import os, zipfile\nP = '/content/pcb'\n"
            "if not os.path.exists(P + '/pyproject.toml'):\n    zipfile.ZipFile(DRIVE + '/pcb_code.zip').extractall(P)\n"
            f"for z in {data_zips!r}:\n"
            "    flag = P + '/.unzipped_' + z\n"
            "    if not os.path.exists(flag):\n"
            "        print('décompression', z, '...')\n"
            "        zipfile.ZipFile(DRIVE + '/' + z).extractall(P)\n"
            "        open(flag, 'w').close()\n"
            "os.makedirs(DRIVE + '/experiments', exist_ok=True)\n"
            "os.makedirs(P + '/results', exist_ok=True)\n"
            "if not os.path.islink(P + '/results/experiments'):\n"
            "    if os.path.isdir(P + '/results/experiments'):\n        os.rename(P + '/results/experiments', P + '/results/experiments_local')\n"
            "    os.symlink(DRIVE + '/experiments', P + '/results/experiments')\n"
            "print('prêt :', os.listdir(P))"),
        code("!pip -q install ultralytics==8.4.208 albumentations==2.0.8 ImageHash==4.3.2 timm==1.0.31 pycocotools onnx onnxslim\n"
             "!pip -q install -e /content/pcb --no-deps"),
    ]


def finish_cells(exps: list[str], name: str) -> list[dict]:
    return [
        md("## 5. Résumé et archive à me renvoyer\nCette cellule affiche le résumé de chaque expérience et crée **`retours/" + name + ".zip`** sur votre Drive."),
        code(
            "import json, os, zipfile, glob\n"
            f"EXPS = {exps!r}\n"
            "os.makedirs(DRIVE + '/retours', exist_ok=True)\n"
            f"zp = DRIVE + '/retours/{name}.zip'\n"
            "with zipfile.ZipFile(zp, 'w', zipfile.ZIP_DEFLATED) as z:\n"
            "    for e in EXPS:\n"
            "        d = DRIVE + '/experiments/' + e\n"
            "        s = d + '/train_summary.json'\n"
            "        print(e, '->', json.load(open(s)) if os.path.exists(s) else 'PAS ENCORE FINI (relancez la cellule 4)')\n"
            "        for f in glob.glob(d + '/**/*', recursive=True):\n"
            "            if os.path.isfile(f) and not f.endswith('last.pt'):\n"
            "                z.write(f, os.path.relpath(f, DRIVE))\n"
            "print('archive :', zp, round(os.path.getsize(zp) / 1e6, 1), 'Mo')"),
    ]


def train_notebook(name, title, exps, data_zips, eta) -> dict:
    cfgs = " ".join(f"configs/experiments/{e}.yaml" for e in exps)
    cells = [md(f"# {name}\n**{title}**\n\nDurée estimée sur une T4 : {eta}. "
                "Si Colab se déconnecte, **relancez simplement toutes les cellules** : les expériences finies sont sautées, "
                "celle qui était en cours reprend à sa dernière époque (fichier `last.pt` sur Drive).")]
    cells += setup_cells(data_zips)
    cells += [md("## 4. Entraîner\nLes journaux défilent ci-dessous. `[done]` = expérience terminée."),
              code(f"%cd /content/pcb\n!python -u scripts/train.py {cfgs}")]
    cells += finish_cells(exps, name)
    return nb(cells)


def anomaly_notebook() -> dict:
    name = "NB07_P2_anomalies"
    cells = [md(f"# {name}\n**Partie 2 — détection d'anomalies sur VisA : PatchCore 256 px (catégorie pcb4 manquante), DINOv2-kNN (E102), PatchCore 512 px (E101).**\n\n"
                "Aucun entraînement de réseau : on extrait des caractéristiques sur les cartes normales. VisA (1,9 Go) est téléchargé directement depuis Amazon S3. "
                "Si le notebook NB06 est déjà fini, la dernière cellule évalue aussi le modèle supervisé E110 sur VisA. Durée estimée : ≈ 1 h 30.")]
    cells += setup_cells([])
    cells += [
        md("## 4a. Télécharger VisA (≈ 3–5 min) et garder pcb1 à pcb4"),
        code("import os, tarfile\nV = '/content/pcb/data/raw/visa'\n"
             "if not os.path.exists(V + '/pcb4'):\n"
             "    import subprocess\n"
             "    subprocess.run(['curl', '-L', '-o', '/content/visa.tar', 'https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar'], check=True)\n"
             "    with tarfile.open('/content/visa.tar') as t:\n"
             "        members = [m for m in t.getmembers() if m.name.split('/')[0] in ('pcb1', 'pcb2', 'pcb3', 'pcb4', 'split_csv')]\n"
             "        t.extractall(V, members=members)\n"
             "    os.remove('/content/visa.tar')\n"
             "print(os.listdir(V))"),
        md("## 4b. Lancer les méthodes"),
        code("%cd /content/pcb\n"
             "!test -f results/experiments/E100_patchcore_wrn50_256/pcb4_outputs.npz || python -u scripts/p2_10_anomaly.py --method E100 --cats pcb4\n"
             "!test -f results/experiments/E102_dinov2s_knn_448/pcb4_outputs.npz || python -u scripts/p2_10_anomaly.py --method E102\n"
             "!test -f results/experiments/E101_patchcore_wrn50_512/pcb4_outputs.npz || python -u scripts/p2_10_anomaly.py --method E101"),
        md("## 4c. (Si NB06 est fini) évaluer le modèle supervisé E110 sur les moitiés A et B de VisA"),
        code("import os\n%cd /content/pcb\n"
             "if os.path.exists('results/experiments/E110_visa_seg_yolo11s/train/weights/best.pt'):\n"
             "    import subprocess\n"
             "    subprocess.run(['python', '-u', 'scripts/p2_11_supervised_visa_eval.py'], check=True)\n"
             "else:\n    print('E110 pas encore entraîné : lancez NB06 puis revenez à cette cellule')"),
    ]
    cells += [md("## 5. Archive à me renvoyer"),
              code("import os, zipfile, glob\nos.makedirs(DRIVE + '/retours', exist_ok=True)\n"
                   "zp = DRIVE + '/retours/NB07_P2_anomalies.zip'\n"
                   "with zipfile.ZipFile(zp, 'w', zipfile.ZIP_DEFLATED) as z:\n"
                   "    for e in ['E100_patchcore_wrn50_256', 'E101_patchcore_wrn50_512', 'E102_dinov2s_knn_448']:\n"
                   "        for f in glob.glob(DRIVE + '/experiments/' + e + '/*'):\n"
                   "            z.write(f, os.path.relpath(f, DRIVE))\n"
                   "    for f in glob.glob(DRIVE + '/experiments/E110_visa_seg_yolo11s/*'):\n"
                   "        if os.path.isfile(f):\n            z.write(f, os.path.relpath(f, DRIVE))\n"
                   "print(zp, round(os.path.getsize(zp) / 1e6, 1), 'Mo')")]
    return nb(cells)


ALL_ORDER = ["E001_baseline_yolo11s", "E010_baseline_seed43", "E011_baseline_seed44", "E002_size_yolo11n",
             "E004_arch_yolo26s", "E005_p2_yolo11s", "E006_photometric_yolo11s", "E007_neg00_yolo11s",
             "E008_negall_yolo11s", "E020_loso_wo_dspcbsd", "E021_loso_wo_pku", "E022_loso_wo_deeppcb",
             "E110_visa_seg_yolo11s", "E111_spots_yolo11s", "E112_solder_cls_yolo11s", "E003_size_yolo11m", "E009_rtdetr_l"]


def archive_all_cell() -> dict:
    return code(
        "import json, os, zipfile, glob\n"
        "os.makedirs(DRIVE + '/retours', exist_ok=True)\n"
        "zp = DRIVE + '/retours/TOUT.zip'\n"
        "with zipfile.ZipFile(zp, 'w', zipfile.ZIP_DEFLATED) as z:\n"
        "    for d in sorted(glob.glob(DRIVE + '/experiments/*')):\n"
        "        s = d + '/train_summary.json'\n"
        "        if os.path.exists(s):\n            print('FINI    ', os.path.basename(d))\n"
        "        elif 'E1' in os.path.basename(d) and not os.path.exists(d + '/train'):\n            print('(anomalies)', os.path.basename(d))\n"
        "        else:\n            print('PAS FINI', os.path.basename(d))\n"
        "        for f in glob.glob(d + '/**/*', recursive=True):\n"
        "            if os.path.isfile(f) and not f.endswith('last.pt'):\n"
        "                z.write(f, os.path.relpath(f, DRIVE))\n"
        "print('archive :', zp, round(os.path.getsize(zp) / 1e6, 1), 'Mo')")


def all_notebook() -> dict:
    cfgs = " ".join(f"configs/experiments/{e}.yaml" for e in ALL_ORDER)
    an = anomaly_notebook()["cells"]
    visa_cells = an[1 + len(setup_cells([])):1 + len(setup_cells([])) + 6]  # 4a, 4b, 4c (md + code each)
    cells = [md("# NB00_TOUT — toutes les expériences dans un seul notebook\n"
                "Enchaîne les 17 entraînements (Partie 1 puis Partie 2), puis la détection d'anomalies VisA, puis crée "
                "`retours/TOUT.zip`. Total ≈ 25 h de GPU T4 : **cela ne tient pas dans une session gratuite**. "
                "Quand Colab s'arrête, rouvrez ce notebook (le lendemain si le quota GPU est épuisé) et relancez **Tout exécuter** : "
                "les expériences finies sont sautées, celle en cours reprend à sa dernière époque.\n\n"
                "**À tout moment**, vous pouvez exécuter seulement la **dernière cellule** (après les cellules 1 à 3) pour créer l'archive "
                "de ce qui est déjà fini et me l'envoyer.")]
    cells += setup_cells(["data_p1_tiles.zip", "data_p2.zip"])
    cells += [md("## 4. Tous les entraînements (ordre de priorité)"), code(f"%cd /content/pcb\n!python -u scripts/train.py {cfgs}")]
    cells += visa_cells
    cells += [md("## 5. Archive de tout ce qui est fini → `retours/TOUT.zip`"), archive_all_cell()]
    return nb(cells)


def nb(cells: list[dict]) -> dict:
    return {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                         "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 0}


def zip_dirs(dst: Path, items: list[Path], exclude_suffix=(".cache",), stored=True) -> None:
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_STORED if stored else zipfile.ZIP_DEFLATED) as z:
        for it in items:
            files = [it] if it.is_file() else [f for f in it.rglob("*") if f.is_file()]
            for f in files:
                if f.suffix in exclude_suffix or "__pycache__" in f.parts:
                    continue
                z.write(f, f.relative_to(ROOT).as_posix())
    print(dst.name, round(dst.stat().st_size / 1e6, 1), "MB")


def main() -> None:
    OUT.mkdir(exist_ok=True)
    zip_dirs(OUT / "pcb_code.zip", [ROOT / "src", ROOT / "configs", ROOT / "scripts", ROOT / "tests", ROOT / "pyproject.toml",
                                    ROOT / "requirements.txt", ROOT / "data/interim/records_visa.jsonl"], stored=False)
    zip_dirs(OUT / "data_p1_tiles.zip", [ROOT / "data/processed/p1_tiles_v1"])
    zip_dirs(OUT / "data_p2.zip", [ROOT / "data/processed/p2_visa_seg", ROOT / "data/processed/p2_spots", ROOT / "data/processed/p2_solder_cls"])
    for name, title, exps, zips, eta in NOTEBOOKS:
        (OUT / f"{name}.ipynb").write_text(json.dumps(train_notebook(name, title, exps, zips, eta), indent=1, ensure_ascii=False), encoding="utf-8")
    (OUT / "NB07_P2_anomalies.ipynb").write_text(json.dumps(anomaly_notebook(), indent=1, ensure_ascii=False), encoding="utf-8")
    print("notebooks:", sorted(p.name for p in OUT.glob("*.ipynb")))


if __name__ == "__main__":
    main()
