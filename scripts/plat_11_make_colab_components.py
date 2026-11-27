"""Generate colab/NB10_composants.ipynb: train + evaluate + export the component detector on Colab.

Data: MyDrive/pcb-detection/data_components.zip if present, otherwise rebuilt on Colab from Hugging Face
with the embedded scripts/plat_10_components_data.py (checked: source SHA-256 + label fingerprint).
Gives back: MyDrive/pcb-detection/retours/components_result.zip
  -> unzip its `component_detector.onnx` + `component_detector.json` into models/components/.

Experiments (one variable at a time, choice made on VALIDATION only, test read once at the end):
  C01  YOLO11s, 640 px,  classes merged (Resistor/Capacitor Jumper -> Resistor/Capacitor)
  C02  YOLO11s, 1280 px, classes merged      <- effect of resolution (median part = 8 px at 640)
  C03  YOLO11s, 1280 px, original 21 classes <- effect of the merge (optional cell)
"""
from __future__ import annotations

import json

from pcbdet.common.paths import ROOT

DRIVE = "/content/drive/MyDrive/pcb-detection"

# The dataset preparation script, embedded so Colab can rebuild the exact same dataset from Hugging Face
_SRC = (ROOT / "scripts/plat_10_components_data.py").read_text(encoding="utf-8")
_IMP = "from pcbdet.common.paths import PROCESSED, RAW, REPORTS, ensure_dir"
assert _IMP in _SRC
PREP = _SRC.replace(_IMP, "PROCESSED, RAW, REPORTS = Path('/content/data'), Path('/content/raw'), Path('/content/reports')\n\n\n"
                          "def ensure_dir(p):\n    p = Path(p)\n    p.mkdir(parents=True, exist_ok=True)\n    return p")
PARQUET_SHA = json.loads((ROOT / "reports/platform/components_dataset_audit.json").read_text(encoding="utf-8"))["sha256"]
LABELS_FP = "4146e847c86137a7bcead04948a0370dce359f875097f8dc6d5bab3993028597"  # sha256 of all label files (\r removed), PC export


def md(t: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(True)}


def code(t: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip("\n").splitlines(True)}


CELLS = [
    md("""
# NB10 — Détecteur de composants (cartes assemblées)

Entraîne un YOLO11s qui localise les composants (résistances, condensateurs, circuits intégrés, connecteurs…)
sur le jeu **RF100 « printed-circuit-board »** (672 images, ≈ 130 000 composants annotés, CC BY 4.0).

* Durée : ≈ 1 h 30 pour C01 + C02 sur un GPU T4 ; C03 (facultatif) ≈ 1 h de plus.
* Les résultats sont écrits **sur Drive au fur et à mesure** : si la session coupe, relancez les cellules, l'entraînement reprend.
* À la fin, récupérez **`MyDrive/pcb-detection/retours/components_result.zip`** et donnez-le à Claude.
"""),
    md("## 1. GPU\nMenu **Exécution → Modifier le type d'exécution → GPU T4**. La cellule doit afficher une carte NVIDIA."),
    code("!nvidia-smi"),
    md("## 2. Installer Ultralytics (même version que le projet)"),
    code("!pip -q install ultralytics==8.4.208 onnx onnxslim"),
    md("""
## 3. Drive et données
Si `data_components.zip` est dans **Mon Drive / pcb-detection/**, il est utilisé. Sinon, le jeu est **reconstruit ici**
avec le même script que sur le PC (`scripts/plat_10_components_data.py`, copié ci-dessous) depuis Hugging Face (≈ 67 Mo),
puis le zip est enregistré sur Drive pour les prochaines fois. Deux contrôles prouvent que c'est **le même jeu** :
les SHA-256 des fichiers source et une empreinte de toutes les étiquettes, calculées sur le PC.
"""),
    code("PREP_SCRIPT = " + repr(PREP) + "\nprint(len(PREP_SCRIPT), 'caractères')"),
    code(f"""
import os, sys, subprocess, zipfile, shutil, glob, json, hashlib, pathlib, yaml
import numpy as np
# Drive if possible (resume after a disconnection); otherwise everything stays in Colab and the result
# zip is downloaded by the browser at the end.
try:
    from google.colab import drive
    drive.mount('/content/drive', timeout_ms=90000)
    DRIVE, ON_DRIVE = '{DRIVE}', True
except Exception as e:
    DRIVE, ON_DRIVE = '/content/pcb-detection', False
    print('Drive non monté :', e, '-> résultats dans', DRIVE, '(téléchargés à la fin)')
os.makedirs(DRIVE, exist_ok=True)
if not os.path.exists('/content/data/components_rf100/data.yaml'):
    if os.path.exists(DRIVE + '/data_components.zip'):
        zipfile.ZipFile(DRIVE + '/data_components.zip').extractall('/content/data')
    else:
        open('/content/plat_10_components_data.py', 'w', encoding='utf-8').write(PREP_SCRIPT)
        subprocess.run([sys.executable, '/content/plat_10_components_data.py'], check=True)
        shutil.copy('/content/data/data_components.zip', DRIVE + '/data_components.zip')
        a = json.load(open('/content/reports/platform/components_dataset_audit.json'))
        SHA_OK = a['sha256'] == {PARQUET_SHA!r}
        print('SHA-256 des fichiers source identiques au PC :', SHA_OK)
SRC = '/content/data/components_rf100'
h = hashlib.sha256()
root = pathlib.Path(SRC)
for p in sorted((root / 'labels').rglob('*.txt'), key=lambda p: p.relative_to(root).as_posix()):
    h.update(p.relative_to(root).as_posix().encode()); h.update(p.read_bytes().replace(b'\\r', b''))
DATA_FP_OK = h.hexdigest() == '{LABELS_FP}'
print('Étiquettes identiques au jeu audité sur le PC :', DATA_FP_OK)
if not DATA_FP_OK:
    print('ATTENTION : le jeu diffère de celui du PC ; l\\'entraînement reste valable mais le noter dans les résultats.')
print({{s: len(glob.glob(f'{{SRC}}/images/{{s}}/*.jpg')) for s in ['train', 'validation', 'test']}}, '(attendu : 548 / 42 / 76)')
names = yaml.safe_load(open(SRC + '/data.yaml'))['names']
print(len(names), 'classes :', names)
"""),
    md("""
## 4. Variante « classes fusionnées »
Dans RF100, « Resistor Jumper » et « Capacitor Jumper » désignent les mêmes petits composants CMS que « Resistor » et
« Capacitor », annotés par d'autres personnes (planche `reports/platform/components_ambiguous_classes.jpg`).
Deux étiquettes pour un même objet gênent l'apprentissage et faussent le comptage de la BOM : on les fusionne.
"""),
    code("""
MERGE = {'Resistor Jumper': 'Resistor', 'Capacitor Jumper': 'Capacitor'}
merged = [n for i, n in sorted(names.items()) if n not in MERGE]
REMAP = np.array([merged.index(MERGE.get(n, n)) for i, n in sorted(names.items())])
DST = '/content/data/components_merged'
if not os.path.exists(DST + '/data.yaml'):
    for split in ['train', 'validation', 'test']:
        shutil.copytree(f'{SRC}/images/{split}', f'{DST}/images/{split}', dirs_exist_ok=True)
        os.makedirs(f'{DST}/labels/{split}', exist_ok=True)
        for f in glob.glob(f'{SRC}/labels/{split}/*.txt'):
            rows = [l.split() for l in open(f).read().splitlines() if l.strip()]
            open(f'{DST}/labels/{split}/' + os.path.basename(f), 'w').write('\\n'.join(' '.join([str(REMAP[int(r[0])])] + r[1:]) for r in rows))
    yaml.safe_dump({'path': DST, 'train': 'images/train', 'val': 'images/validation', 'test': 'images/test',
                    'names': dict(enumerate(merged))}, open(DST + '/data.yaml', 'w'), sort_keys=False)
d = yaml.safe_load(open(SRC + '/data.yaml')); d['path'] = SRC
yaml.safe_dump(d, open(SRC + '/data_abs.yaml', 'w'), sort_keys=False)
print(len(merged), 'classes fusionnées :', merged)
"""),
    md("## 5. Expériences\nUne seule variable change à chaque fois. Graine 42."),
    code("""
from ultralytics import YOLO
RUNS = DRIVE + '/components_runs'
EXPS = {
    'C01_y11s_640_merged':   dict(data=DST + '/data.yaml', imgsz=640,  batch=16),
    'C02_y11s_1280_merged':  dict(data=DST + '/data.yaml', imgsz=1280, batch=8),
    'C03_y11s_1280_orig21':  dict(data=SRC + '/data_abs.yaml', imgsz=1280, batch=8),
}

def train(eid):
    e, d = EXPS[eid], f'{RUNS}/{eid}'
    if os.path.exists(d + '/DONE'):
        print('déjà fait :', eid); return
    if os.path.exists(d + '/weights/last.pt'):
        print('reprise :', eid)
        YOLO(d + '/weights/last.pt').train(resume=True)
    else:
        YOLO('yolo11s.pt').train(data=e['data'], imgsz=e['imgsz'], batch=e['batch'], epochs=150, patience=30, seed=42,
                                 deterministic=True, project=RUNS, name=eid, exist_ok=True, fliplr=0.5, flipud=0.5,
                                 degrees=0.0, mosaic=1.0, close_mosaic=15, max_det=1000, cos_lr=True, workers=2, plots=True)
    open(d + '/DONE', 'w').write('ok')
"""),
    code("train('C01_y11s_640_merged')"),
    code("train('C02_y11s_1280_merged')"),
    md("### Facultatif : effet de la fusion des classes (≈ 1 h)\nSautez cette cellule si la session est courte."),
    code("train('C03_y11s_1280_orig21')"),
    md("""
## 6. Évaluation
* **Métriques officielles** (mAP50, mAP50-95, par classe) sur validation et test.
* **Comptage** (ce qui compte pour la BOM) : pour chaque classe, erreur relative = Σ|compté − annoté| / Σ annoté.
  Le seuil de confiance est choisi **sur la validation** (erreur totale minimale), puis appliqué tel quel au test.
* Rappel : les annotations RF100 sont **incomplètes** (des composants ne sont pas annotés). Une partie des « fausses
  détections » sont de vrais composants : précision et erreur de comptage sont donc pessimistes.
"""),
    code("""
NC = len(merged)
def gt_counts(split):
    out = {}
    for f in glob.glob(f'{DST}/labels/{split}/*.txt'):
        c = [int(l.split()[0]) for l in open(f).read().splitlines() if l.strip()]
        out[os.path.basename(f)[:-4]] = np.bincount(np.array(c, int), minlength=NC)
    return out

def predictions(model, split, imgsz):
    out = {}
    for r in model.predict(f'{DST}/images/{split}', imgsz=imgsz, conf=0.05, max_det=1000, stream=True, verbose=False):
        c = r.boxes.cls.cpu().numpy().astype(int)
        if len(model.names) != NC:            # model trained on the 21 original classes -> merged ids
            c = REMAP[c]
        out[os.path.splitext(os.path.basename(r.path))[0]] = (c, r.boxes.conf.cpu().numpy())
    return out

def count_errors(gt, pr, thr):
    G = np.array([gt[k] for k in sorted(gt)])
    P = np.array([np.bincount(pr.get(k, (np.zeros(0, int), np.zeros(0)))[0][pr.get(k, (np.zeros(0, int), np.zeros(0)))[1] >= thr], minlength=NC) for k in sorted(gt)])
    per_class = np.abs(P - G).sum(0) / np.maximum(G.sum(0), 1)
    return dict(total_rel_error=float(np.abs(P - G).sum() / G.sum()),
                per_class_rel_error={merged[i]: round(float(per_class[i]), 4) for i in range(NC) if G[:, i].sum() > 0},
                gt_per_class={merged[i]: int(G[:, i].sum()) for i in range(NC)},
                exact_count_rate={merged[i]: round(float((P[:, i] == G[:, i])[G[:, i] > 0].mean()), 4) for i in range(NC) if (G[:, i] > 0).any()})

RESULTS = {}
for eid, e in EXPS.items():
    w = f'{RUNS}/{eid}/weights/best.pt'
    if not os.path.exists(f'{RUNS}/{eid}/DONE'):
        print('pas entraîné :', eid); continue
    m = YOLO(w)
    res = {'imgsz': e['imgsz'], 'n_classes_trained': len(m.names)}
    for split in ['val', 'test']:
        data = e['data']
        v = m.val(data=data, split=split, imgsz=e['imgsz'], batch=8, conf=0.001, iou=0.6, max_det=1000, plots=False, verbose=False)
        res[f'{split}_map50'] = float(v.box.map50); res[f'{split}_map50_95'] = float(v.box.map)
        res[f'{split}_recall'] = float(v.box.mr); res[f'{split}_precision'] = float(v.box.mp)
        res[f'{split}_ap50_per_class'] = {m.names[int(c)]: round(float(a), 4) for c, a in zip(v.box.ap_class_index, v.box.ap50)}
    gt_v, gt_t = gt_counts('validation'), gt_counts('test')
    pv, pt = predictions(m, 'validation', e['imgsz']), predictions(m, 'test', e['imgsz'])
    grid = np.round(np.arange(0.10, 0.71, 0.05), 2)
    errs = [count_errors(gt_v, pv, t)['total_rel_error'] for t in grid]
    thr = float(grid[int(np.argmin(errs))])
    res['count_threshold_from_val'] = thr
    res['val_counting'] = count_errors(gt_v, pv, thr)
    res['test_counting'] = count_errors(gt_t, pt, thr)
    RESULTS[eid] = res
    print(eid, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items() if isinstance(v, (int, float))})
json.dump(RESULTS, open(RUNS + '/evaluation.json', 'w'), indent=1)
"""),
    md("## 7. Choix (sur la validation) et export ONNX pour la plateforme (CPU)"),
    code("""
best = min(RESULTS, key=lambda k: RESULTS[k]['val_counting']['total_rel_error'])
print('modèle retenu (validation) :', best)
e, m = EXPS[best], YOLO(f'{RUNS}/{best}/weights/best.pt')
onnx = m.export(format='onnx', imgsz=e['imgsz'], opset=17, simplify=True, dynamic=False)
out = DRIVE + '/retours/components'
os.makedirs(out, exist_ok=True)
shutil.copy(onnx, out + '/component_detector.onnx')
r = RESULTS[best]
meta = {'names': [m.names[i] for i in range(len(m.names))], 'imgsz': e['imgsz'], 'resize': 'stretch',
        'conf': r['count_threshold_from_val'], 'max_det': 1000, 'source': best, 'data_identical_to_pc_audit': DATA_FP_OK,
        'dataset': 'RF100 printed-circuit-board (CC BY 4.0), classes Resistor/Capacitor Jumper fusionnées' if len(m.names) == NC else 'RF100 printed-circuit-board, 21 classes',
        'metrics': {k: v for k, v in r.items() if not k.endswith('per_class')}}
json.dump(meta, open(out + '/component_detector.json', 'w'), indent=1)
for f in ['results.csv', 'confusion_matrix_normalized.png', 'BoxPR_curve.png', 'val_batch0_pred.jpg', 'val_batch0_labels.jpg', 'args.yaml']:
    for eid in RESULTS:
        p = f'{RUNS}/{eid}/{f}'
        if os.path.exists(p):
            os.makedirs(f'{out}/{eid}', exist_ok=True); shutil.copy(p, f'{out}/{eid}/{f}')
shutil.copy(RUNS + '/evaluation.json', out + '/evaluation.json')
shutil.make_archive(DRIVE + '/retours/components_result', 'zip', out)
print('À récupérer :', DRIVE + '/retours/components_result.zip')
from google.colab import files
files.download(DRIVE + '/retours/components_result.zip')  # also saved by the browser in Downloads
"""),
]


def c03_only(cells: list[dict]) -> list[dict]:
    """NB10b: the same notebook reduced to the C03 ablation (original 21 classes), for a separate Colab session.
    C01/C02 are already trained (results in reports/platform/components_training/); C03 is evaluated with exactly the
    same code (its 21 classes are remapped to the 19 merged ones for counting) and exported only if it is better on
    VALIDATION than C02 (val counting error of C02: read from component_detector.json)."""
    out = []
    for c in cells:
        src = "".join(c["source"])
        if c["cell_type"] == "code" and src.strip() in ("train('C01_y11s_640_merged')", "train('C02_y11s_1280_merged')"):
            continue
        if c["cell_type"] == "markdown" and src.startswith("### Facultatif"):
            c = dict(c, source=["### C03 : effet de la fusion des classes (≈ 1 h)"])
        src = src.replace("""    'C01_y11s_640_merged':   dict(data=DST + '/data.yaml', imgsz=640,  batch=16),
    'C02_y11s_1280_merged':  dict(data=DST + '/data.yaml', imgsz=1280, batch=8),
""", "")
        src = src.replace("best = min(RESULTS, key=lambda k: RESULTS[k]['val_counting']['total_rel_error'])",
                          f"C02_VAL = {C02_VAL!r}  # validation counting error of the installed C02\n"
                          "best = 'C03_y11s_1280_orig21'\n"
                          "print('C03 val', RESULTS[best]['val_counting']['total_rel_error'], 'vs C02 val', C02_VAL)")
        src = src.replace("components_result", "components_C03_result")
        out.append(dict(c, source=src.splitlines(True)) if c["cell_type"] == "code" else c)
    return out


C02_VAL = None


def main() -> None:
    import sys
    global C02_VAL
    if "--c03" in sys.argv:
        meta = json.loads((ROOT / "models/components/component_detector.json").read_text(encoding="utf-8"))
        C02_VAL = meta["metrics"]["val_counting"]["total_rel_error"]
        nb = {"cells": c03_only(CELLS), "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
                                                    "kernelspec": {"display_name": "Python 3", "name": "python3"}},
              "nbformat": 4, "nbformat_minor": 0}
        p = ROOT / "colab/NB10b_composants_C03.ipynb"
        p.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
        print("->", p)
        return
    nb = {"cells": CELLS, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
                                       "kernelspec": {"display_name": "Python 3", "name": "python3"}},
          "nbformat": 4, "nbformat_minor": 0}
    p = ROOT / "colab/NB10_composants.ipynb"
    p.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print("->", p)


if __name__ == "__main__":
    main()
