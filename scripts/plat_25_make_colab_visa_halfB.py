"""Build colab/NB12_visa_moitie_B.ipynb: a CPU-only Colab notebook that downloads VisA (official S3 bucket) and
zips the ORIGINAL JPEGs of half B of the pcb1..pcb4 test sets (the half never used to choose thresholds), so the
deployed PCBA models can be evaluated on them on this PC (scripts/plat_26_pcba_alignment_halfB.py).

Why not evaluate on Colab: the deployed models (ONNX 106 MB + banks) cannot be uploaded through the browser
(10 MB per file) and the notebooks must not depend on Drive. The images go the other way (one zip, ≈ 150-250 MB).
Half B is read from data/interim/records_visa.jsonl (same split as NB11 / scripts/plat_20_pcba_anomaly.py).
Run: ./.venv/Scripts/python.exe -I scripts/plat_25_make_colab_visa_halfB.py
"""
from __future__ import annotations

import json

from pcbdet.common.paths import ROOT

OUT = ROOT / "colab/NB12_visa_moitie_B.ipynb"


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")}


def main() -> None:
    items = []
    for line in (ROOT / "data/interim/records_visa.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["split"] == "test_b" and r["meta"]["category"] in ("pcb1", "pcb2", "pcb3", "pcb4"):
            rel = r["path"].split("data/raw/visa/", 1)[1]          # e.g. pcb1/Data/Images/Normal/0499.JPG
            items.append([rel, r["meta"]["category"], r["meta"]["label"]])
    items.sort()
    cells = [
        md(f"""
# NB12 — VisA moitié B (pcb1–pcb4) pour l'évaluation du redressement — **CPU suffit**

Ce notebook ne calcule rien : il télécharge VisA depuis le dépôt officiel (Amazon S3, CC BY 4.0) et met dans un zip
les **{len(items)} photos originales** de la moitié B du test (celle qui n'a jamais servi à régler les seuils).
L'évaluation se fait ensuite sur le PC avec les modèles déployés (`scripts/plat_26_pcba_alignment_halfB.py`).

* Type d'exécution : **CPU** (pas besoin de GPU). Durée ≈ 5–8 min.
* Si le téléchargement automatique du zip ne démarre pas : panneau **Fichiers** → `visa_moitie_B.zip` → clic droit → Télécharger.
"""),
        code("ITEMS = " + json.dumps(items) + "\nprint(len(ITEMS), 'images')"),
        code("""
import os, tarfile, subprocess, zipfile, json, collections
os.makedirs('/content/out', exist_ok=True)
if not os.path.exists('/content/visa.tar'):
    subprocess.run(['curl', '-sL', '-o', '/content/visa.tar',
                    'https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar'], check=True)
want = {it[0]: it for it in ITEMS}
found = collections.Counter()
with tarfile.open('/content/visa.tar') as t, zipfile.ZipFile('/content/visa_moitie_B.zip', 'w', zipfile.ZIP_STORED) as z:
    for m in t:
        if m.name in want:
            rel, cat, label = want[m.name]
            z.writestr(f"{cat}/{label}/{os.path.basename(rel)}", t.extractfile(m).read())   # original bytes, no re-encoding
            found[(cat, label)] += 1
    z.writestr('items.json', json.dumps(ITEMS))
print(sum(found.values()), 'sur', len(ITEMS), dict(found))
print(round(os.path.getsize('/content/visa_moitie_B.zip') / 1e6, 1), 'Mo')
"""),
        code("""
from google.colab import files
files.download('/content/visa_moitie_B.zip')
"""),
    ]
    nb = {"cells": cells, "metadata": {"colab": {"provenance": []}, "kernelspec": {"name": "python3", "display_name": "Python 3"},
                                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 0}
    OUT.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print(OUT, len(items), "images")


if __name__ == "__main__":
    main()
