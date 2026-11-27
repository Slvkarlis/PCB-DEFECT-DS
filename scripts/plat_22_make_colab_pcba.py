"""Generate colab/NB11_anomalies_pcba.ipynb (self-contained: no Google Drive needed).

The project code needed on Colab (src/pcbdet, the two scripts, records_visa.jsonl, pyproject.toml) is embedded in
the notebook as a base64 zip; VisA is downloaded from its official S3 bucket; results are downloaded by the browser.
  1. scripts/plat_20_pcba_anomaly.py  PatchCore 10 % / 1 %, PaDiM + CPU export  -> pcba_result.zip
  2. scripts/plat_21_efficientad.py   EfficientAD (anomalib), run last          -> pcba_efficientad.zip
"""
from __future__ import annotations

import base64
import io
import json
import sys
import zipfile

from pcbdet.common.paths import ROOT

FILES = ["pyproject.toml", "scripts/plat_20_pcba_anomaly.py", "scripts/plat_21_efficientad.py", "data/interim/records_visa.jsonl"]


def md(t: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(True)}


def code(t: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip("\n").splitlines(True)}


def code_zip_b64() -> str:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for f in FILES:
            z.write(ROOT / f, f)
        for p in sorted((ROOT / "src/pcbdet").rglob("*.py")):
            z.write(p, p.relative_to(ROOT).as_posix())
    return base64.b64encode(buf.getvalue()).decode()


def main() -> None:
    b64 = code_zip_b64()
    cells = [
        md("""
# NB11 — Anomalies sur cartes assemblées (VisA pcb1–pcb4)

Méthodes **non supervisées** (apprises sur des cartes normales seulement), même protocole que la partie 2 :
seuils choisis sur la moitié A du test, résultats sur la moitié B.
* **PatchCore 10 %** (référence, = E100) · **PatchCore 1 %** (version installable sur CPU) · **PaDiM** · **EfficientAD** (anomalib, en dernier).
* Aucun Google Drive : le code est inclus dans le notebook, VisA est téléchargé depuis Amazon S3, les résultats sont
  téléchargés par le navigateur (`pcba_result.zip`, puis `pcba_efficientad.zip`).
* Durée : ≈ 30–45 min pour la partie 1, ≈ 45 min pour EfficientAD. GPU T4.
"""),
        code("!nvidia-smi --query-gpu=name,memory.total --format=csv"),
        md("## 1. Code du projet (inclus) et dépendances"),
        code("CODE_B64 = '" + b64 + "'\nprint(len(CODE_B64), 'caractères')"),
        code("""
import base64, io, zipfile, os, sys, subprocess
zipfile.ZipFile(io.BytesIO(base64.b64decode(CODE_B64))).extractall('/content/pcb')
sys.path.insert(0, '/content/pcb/src')
subprocess.run([sys.executable, '-m', 'pip', '-q', 'install', 'onnx', 'onnxruntime'], check=True)
print(sorted(os.listdir('/content/pcb')))
"""),
        md("## 2. Télécharger VisA (≈ 1,9 Go, 3–5 min) et garder pcb1 à pcb4"),
        code("""
import os, tarfile, subprocess
V = '/content/pcb/data/raw/visa'
if not os.path.exists(V + '/pcb4'):
    subprocess.run(['curl', '-sL', '-o', '/content/visa.tar', 'https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar'], check=True)
    with tarfile.open('/content/visa.tar') as t:
        t.extractall(V, members=[m for m in t.getmembers() if m.name.split('/')[0] in ('pcb1', 'pcb2', 'pcb3', 'pcb4', 'split_csv')])
    os.remove('/content/visa.tar')
print(sorted(os.listdir(V)))
"""),
        md("## 3. PatchCore 10 % / 1 % et PaDiM, export CPU (≈ 30–45 min)"),
        code("!cd /content/pcb && PYTHONPATH=src python -u scripts/plat_20_pcba_anomaly.py --out /content/out 2>&1 | grep -v Warning"),
        code("""
import shutil
from google.colab import files
shutil.make_archive('/content/pcba_result', 'zip', '/content/out')
files.download('/content/pcba_result.zip')
"""),
        md("## 4. EfficientAD (anomalib) — en dernier\nL'installation d'anomalib peut changer des versions de paquets : c'est pour cela que cette étape vient après le téléchargement des résultats."),
        code("""
import subprocess, sys
r = subprocess.run([sys.executable, '-m', 'pip', '-q', 'install', 'anomalib'], capture_output=True, text=True)
print(r.returncode, r.stdout[-1500:], r.stderr[-1500:])
"""),
        code("!cd /content/pcb && PYTHONPATH=src python -u scripts/plat_21_efficientad.py --out /content/out2 --steps 8000 2>&1 | grep -vi warning | tail -60"),
        code("""
import os, shutil
from google.colab import files
os.makedirs('/content/out2', exist_ok=True)
shutil.make_archive('/content/pcba_efficientad', 'zip', '/content/out2')
files.download('/content/pcba_efficientad.zip')
"""),
    ]
    if "--effad-only" in sys.argv:          # NB11b: EfficientAD alone (PatchCore / PaDiM already done)
        cells = [md("""
# NB11b — EfficientAD seul (VisA pcb1–pcb4)

PatchCore et PaDiM sont déjà faits (NB11). Ce notebook n'exécute qu'**EfficientAD-S** (anomalib), ≈ 20 min par produit
sur un T4. Les résultats sont enregistrés **après chaque produit** : en cas de coupure, téléchargez quand même
`/content/out2/summary_efficientad.json` (panneau **Fichiers** à gauche → clic droit → Télécharger).
* Gardez l'onglet **ouvert et visible** (Colab coupe les sessions jugées inactives).
* Si le téléchargement automatique du zip ne démarre pas : panneau **Fichiers** → `pcba_efficientad.zip` → Télécharger.
""")] + cells[1:7] + cells[10:12] + [
            code("!cd /content/pcb && PYTHONPATH=src python -u scripts/plat_21_efficientad.py --out /content/out2 --steps 8000 2>&1 | grep -vi warning | grep -v 'it/s'"),
            cells[-1]]
    nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
                                       "kernelspec": {"display_name": "Python 3", "name": "python3"}}, "nbformat": 4, "nbformat_minor": 0}
    p = ROOT / ("colab/NB11b_efficientad.ipynb" if "--effad-only" in sys.argv else "colab/NB11_anomalies_pcba.ipynb")
    p.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print("->", p, f"{p.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
