"""Figures for the course (docs/cours/figures/), built from OUR data. Re-runnable at any time.

fig01_image_pixels.png      an image is an array of numbers (DsPCBSD+ defect, pixel values)
fig02_convolution.png       a 3x3 edge filter slid over a PCB crop
fig03_resolution_collapse.png the SAME PKU defect: whole photo shrunk to 640 px vs 640 px tile at x0.5
fig04_tiling_grid.png       overlapping 640 px tiles on a PKU board (x0.5)
fig05_iou.png               IoU between a ground-truth box and predictions on a real defect
"""
from __future__ import annotations

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

from pcbdet.common.paths import INTERIM, ROOT, ensure_dir
from pcbdet.data.records import load_records
from pcbdet.data.tiling import resize, tile_starts

OUT = ensure_dir(ROOT / "docs" / "cours" / "figures")


def rgb(img):
    return img[:, :, ::-1]


def fig01():
    recs = [r for r in load_records(INTERIM / "records_final_dspcbsd.jsonl") if r.split == "train"]
    r = next(r for r in recs if any(b.cls == "spur" for b in r.boxes) and r.width == 226)
    img = cv2.imread(str(r.abspath))
    b = next(b for b in r.boxes if b.cls == "spur")
    cx, cy = int((b.x1 + b.x2) / 2), int((b.y1 + b.y2) / 2)
    z = img[cy - 4:cy + 4, cx - 4:cx + 4]
    fig, ax = plt.subplots(1, 3, figsize=(16, 5.2))
    ax[0].imshow(rgb(img))
    ax[0].add_patch(patches.Rectangle((b.x1, b.y1), b.w, b.h, fill=False, ec="red", lw=2))
    ax[0].add_patch(patches.Rectangle((cx - 4, cy - 4), 8, 8, fill=False, ec="yellow", lw=1.5))
    ax[0].set_title(f"Image DsPCBSD+ 226×226 px\n(rouge : défaut « spur », jaune : zone 8×8 agrandie)")
    ax[1].imshow(rgb(z), interpolation="nearest")
    ax[1].set_title("La zone jaune agrandie : 8×8 = 64 pixels")
    g = cv2.cvtColor(z, cv2.COLOR_BGR2GRAY)
    ax[2].imshow(g, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    for i in range(8):
        for j in range(8):
            ax[2].text(j, i, str(g[i, j]), ha="center", va="center", color="red" if g[i, j] > 128 else "yellow", fontsize=9)
    ax[2].set_title("Ce que « voit » l'ordinateur : un nombre par pixel\n(0 = noir, 255 = blanc ; en couleur : 3 nombres R, V, B)")
    for a in ax:
        a.set_xticks([])
        a.set_yticks([])
    fig.tight_layout()
    fig.savefig(OUT / "fig01_image_pixels.png", dpi=120)
    plt.close(fig)


def fig02():
    recs = [r for r in load_records(INTERIM / "records_final_dspcbsd.jsonl") if r.split == "train" and r.meta["prefix"] == "E"]
    r = recs[3]
    g = cv2.cvtColor(cv2.imread(str(r.abspath)), cv2.COLOR_BGR2GRAY).astype(np.float32)
    k = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], np.float32)
    out = cv2.filter2D(g, -1, k)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.8), gridspec_kw={"width_ratios": [1, 0.55, 1]})
    ax[0].imshow(g, cmap="gray")
    ax[0].set_title("Entrée : pistes (niveaux de gris)")
    ax[1].imshow(k, cmap="bwr", vmin=-2, vmax=2)
    for i in range(3):
        for j in range(3):
            ax[1].text(j, i, int(k[i, j]), ha="center", va="center", fontsize=16)
    ax[1].set_title("Filtre 3×3 (« noyau »)\nqui glisse sur l'image")
    ax[2].imshow(out, cmap="bwr", vmin=-np.abs(out).max(), vmax=np.abs(out).max())
    ax[2].set_title("Sortie : réagit aux bords verticaux\n(rouge = sombre→clair, bleu = clair→sombre)")
    for a in ax:
        a.set_xticks([])
        a.set_yticks([])
    fig.tight_layout()
    fig.savefig(OUT / "fig02_convolution.png", dpi=120)
    plt.close(fig)


def fig03_04():
    recs = [r for r in load_records(INTERIM / "records_final_pku.jsonl") if r.split == "test" and not r.meta.get("template")]
    # the SMALLEST annotated defect of the PKU test boards (worst case for resolution collapse)
    r, k = min(((r, k) for r in recs for k in range(len(r.boxes))),
               key=lambda t: (t[0].boxes[t[1]].w * t[0].boxes[t[1]].h))
    img = cv2.imread(str(r.abspath))
    b = r.boxes_array()[k]
    cls_name = r.boxes[k].cls
    H, W = img.shape[:2]
    s640 = 640 / max(H, W)
    small = cv2.resize(img, (int(W * s640), int(H * s640)), interpolation=cv2.INTER_AREA)
    tile_img = resize(img, 0.5)
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    def crop(im, f, half):
        x, y = int(cx * f), int(cy * f)
        return im[max(0, y - half):y + half, max(0, x - half):x + half], (x - max(0, x - half), y - max(0, y - half))
    c_small, o1 = crop(small, s640, 40)
    c_tile, o2 = crop(tile_img, 0.5, 100)
    c_orig, o3 = crop(img, 1.0, 200)
    bw, bh = b[2] - b[0], b[3] - b[1]
    fig, ax = plt.subplots(1, 4, figsize=(19, 5))
    ax[0].imshow(rgb(small))
    ax[0].add_patch(patches.Rectangle((b[0] * s640, b[1] * s640), (b[2] - b[0]) * s640, (b[3] - b[1]) * s640, fill=False, ec="red", lw=1.5))
    ax[0].set_title(f"1re tentative : la photo {W}×{H} px\nréduite à {small.shape[1]}×{small.shape[0]} px (×{s640:.2f})")
    ax[1].imshow(rgb(c_small), interpolation="nearest")
    for a_, (ox, oy), f in ((ax[1], o1, s640), (ax[2], o2, 0.5), (ax[3], o3, 1.0)):
        a_.add_patch(patches.Rectangle((ox - bw * f / 2, oy - bh * f / 2), bw * f, bh * f, fill=False, ec="red", lw=1.5))
    ax[1].set_title(f"…le défaut y fait {int((b[2]-b[0])*s640)}×{int((b[3]-b[1])*s640)} px\n(boîte annotée ; le défaut lui-même est plus petit)")
    ax[2].imshow(rgb(c_tile), interpolation="nearest")
    ax[2].set_title(f"Notre tuile (photo ×0,5) : {int((b[2]-b[0])*0.5)}×{int((b[3]-b[1])*0.5)} px\nmême défaut, 2,3× plus de pixels")
    ax[3].imshow(rgb(c_orig), interpolation="nearest")
    ax[3].set_title(f"Photo originale : {int(b[2]-b[0])}×{int(b[3]-b[1])} px")
    for a in ax:
        a.set_xticks([])
        a.set_yticks([])
    fig.suptitle(f"Le plus petit défaut annoté des cartes PKU de test (« {cls_name} », {r.image_id}) vu à trois résolutions", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.9])
    fig.savefig(OUT / "fig03_resolution_collapse.png", dpi=120)
    plt.close(fig)
    # tiling grid
    th, tw = tile_img.shape[:2]
    fig, ax = plt.subplots(figsize=(10, 10 * th / tw))
    ax.imshow(rgb(tile_img))
    cols = plt.cm.tab10.colors
    k = 0
    for y0 in tile_starts(th, 640, 0.2):
        for x0 in tile_starts(tw, 640, 0.2):
            ax.add_patch(patches.Rectangle((x0 + 3, y0 + 3), 634, 634, fill=False, ec=cols[k % 10], lw=2.5))
            ax.text(x0 + 12, y0 + 40, f"tuile {k + 1}", color=cols[k % 10], fontsize=11, weight="bold")
            k += 1
    for bb in r.boxes_array() * 0.5:
        ax.add_patch(patches.Rectangle((bb[0], bb[1]), bb[2] - bb[0], bb[3] - bb[1], fill=False, ec="red", lw=2))
    ax.set_title(f"Découpage en {k} tuiles de 640 px avec 20 % de chevauchement (photo PKU ×0,5 = {tw}×{th} px)")
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(OUT / "fig04_tiling_grid.png", dpi=110)
    plt.close(fig)


def fig05():
    recs = [r for r in load_records(INTERIM / "records_final_deeppcb.jsonl") if r.split == "train" and not r.meta.get("template")]
    r = recs[0]
    img = cv2.imread(str(r.abspath))
    b = r.boxes_array()[0]
    w, h = b[2] - b[0], b[3] - b[1]
    preds = [("IoU ≈ 0,8 : bonne détection", b + np.array([3, 2, 3, 2])),
             ("IoU ≈ 0,4 : trouvée mais mal cadrée", b + np.array([w * 0.35, h * 0.3, w * 0.35, h * 0.3])),
             ("IoU = 0 : à côté", b + np.array([w * 1.6, 0, w * 1.6, 0]))]
    fig, ax = plt.subplots(1, 3, figsize=(15, 5))
    pad = int(max(w, h) * 2.2)
    x0, y0 = int(max(0, b[0] - pad)), int(max(0, b[1] - pad))
    for a, (t, p) in zip(ax, preds):
        a.imshow(rgb(img[y0:int(b[3] + pad), x0:int(b[2] + pad)]))
        a.add_patch(patches.Rectangle((b[0] - x0, b[1] - y0), w, h, fill=False, ec="lime", lw=3, label="vérité terrain"))
        a.add_patch(patches.Rectangle((p[0] - x0, p[1] - y0), p[2] - p[0], p[3] - p[1], fill=False, ec="red", lw=2, ls="--", label="prédiction"))
        ix = max(0, min(b[2], p[2]) - max(b[0], p[0])) * max(0, min(b[3], p[3]) - max(b[1], p[1]))
        iou = ix / (w * h + (p[2] - p[0]) * (p[3] - p[1]) - ix)
        a.set_title(f"{t}\nIoU calculé = {iou:.2f}")
        a.set_xticks([])
        a.set_yticks([])
    ax[0].legend(loc="lower left")
    fig.suptitle("IoU = surface commune / surface totale des deux boîtes (défaut DeepPCB)")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(OUT / "fig05_iou.png", dpi=120)
    plt.close(fig)


def fig06():
    """Detection grids P2/P3/P4/P5 drawn over a small real defect (DsPCBSD+, x1.416 as in training)."""
    recs = [r for r in load_records(INTERIM / "records_final_dspcbsd.jsonl") if r.split == "train" and r.width == 226]
    r, b = next((r, b) for r in recs for b in r.boxes if b.cls == "mouse_bite" and 9 <= b.w <= 12 and 9 <= b.h <= 12)
    img = resize(cv2.imread(str(r.abspath)), 1.41593)
    f = 1.41593
    cx, cy = (b.x1 + b.x2) / 2 * f, (b.y1 + b.y2) / 2 * f
    half = 32
    x0, y0 = int(cx - half), int(cy - half)
    crop = img[max(0, y0):y0 + 2 * half, max(0, x0):x0 + 2 * half]
    fig, ax = plt.subplots(1, 4, figsize=(17, 4.6))
    for a, (name, stride) in zip(ax, [("P2 (pas 4)", 4), ("P3 (pas 8)", 8), ("P4 (pas 16)", 16), ("P5 (pas 32)", 32)]):
        a.imshow(rgb(crop), interpolation="nearest", extent=(x0, x0 + crop.shape[1], y0 + crop.shape[0], y0))
        for g in range((x0 // stride) * stride, x0 + 2 * half + 1, stride):
            a.axvline(g, color="yellow", lw=0.8)
        for g in range((y0 // stride) * stride, y0 + 2 * half + 1, stride):
            a.axhline(g, color="yellow", lw=0.8)
        a.add_patch(patches.Rectangle((b.x1 * f, b.y1 * f), b.w * f, b.h * f, fill=False, ec="red", lw=2))
        n = int(np.ceil(b.w * f / stride)) * int(np.ceil(b.h * f / stride))
        a.set_title(name + "\n" + f"le défaut ({b.w * f:.0f}×{b.h * f:.0f} px) touche ~{n} case(s)")
        a.set_xlim(x0, x0 + 2 * half)
        a.set_ylim(y0 + 2 * half, y0)
        a.set_xticks([])
        a.set_yticks([])
    fig.suptitle("Les grilles de détection de YOLO sur une morsure de souris réelle (DsPCBSD+) : plus le pas est grand, moins le défaut a de cases pour lui")
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(OUT / "fig06_strides.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    fig06()
    fig01()
    fig02()
    fig03_04()
    fig05()
    print("figures in", OUT)
