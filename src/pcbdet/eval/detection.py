"""Detection metrics, independent of Ultralytics (so that every model and every pipeline - tiled,
whole-image, ONNX - is scored by the same code on ORIGINAL full images).

Conventions
-----------
* Matching is COCO-style: predictions sorted by decreasing score, each one greedily takes the best
  still-free ground truth (GT) of the same class with IoU >= threshold.  Because of this greedy
  order, "GT g is recalled at confidence t" <=> "the prediction that matched g has score >= t":
  we store that score per GT, so recall at ANY confidence threshold is free to compute.
* AP = COCO 101-point interpolated area under the precision/recall curve.
* Size ranges follow COCO's rule: GTs outside the range are "ignored" (a prediction matching
  them is neither TP nor FP) and unmatched predictions outside the range are ignored too.
* IoU thresholds: 0.50:0.95 (standard) + 0.10 ("lenient": the defect was found, box imprecise).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from pcbdet.common.boxes import iou_matrix

IOU_STD = np.round(np.arange(0.5, 0.951, 0.05), 2)
IOU_ALL = np.concatenate([[0.1], IOU_STD])           # index 0 = lenient, index 1 = 0.50
REC_PTS = np.linspace(0, 1, 101)
SIZE_RANGES = {"all": (0, 1e9), "tiny<16": (0, 16), "small16-32": (16, 32), "medium32-64": (32, 64), "large>=64": (64, 1e9)}


@dataclass
class ImageEval:
    image_id: str
    source: str
    gt_boxes: np.ndarray
    gt_cls: np.ndarray
    pred_boxes: np.ndarray
    pred_scores: np.ndarray
    pred_cls: np.ndarray
    size_scale: float = 1.0          # factor applied to box sizes for size buckets (model-input scale)
    template: bool = False           # defect-free reference image


@dataclass
class MatchTable:
    """Flattened per-prediction / per-GT matching results for one (class-set, size-range)."""
    pred_score: np.ndarray           # (P,)
    pred_tp: np.ndarray              # (P, T) bool
    pred_ignore: np.ndarray          # (P, T) bool
    pred_img: np.ndarray             # (P,) image index
    gt_match_score: np.ndarray       # (G, T) score of matching pred, 0 if missed
    gt_ignore: np.ndarray            # (G,) bool
    gt_img: np.ndarray               # (G,)
    gt_size: np.ndarray              # (G,)
    n_images: int = 0


def _match_one(gb, pb, ps, gt_ign, pred_size_out, iou_thrs):
    """Greedy matching for one image & one class. Returns tp(P,T), ign(P,T), gt_score(G,T)."""
    P, G, T = len(pb), len(gb), len(iou_thrs)
    tp = np.zeros((P, T), bool)
    ign = np.zeros((P, T), bool)
    gscore = np.zeros((G, T))
    if P == 0:
        return tp, ign, gscore
    order = np.argsort(-ps, kind="stable")
    if G == 0:
        ign[:] = pred_size_out[:, None]
        return tp, ign, gscore
    ious = iou_matrix(pb, gb)
    # COCO: non-ignored GTs first so that a pred prefers a real GT over an ignored one
    gorder = np.argsort(gt_ign, kind="stable")
    for t, thr in enumerate(iou_thrs):
        taken = np.zeros(G, bool)
        for p in order:
            best, best_iou = -1, thr - 1e-12
            for g in gorder:
                if taken[g]:
                    continue
                if best >= 0 and not gt_ign[best] and gt_ign[g]:
                    break  # already matched a real GT, ignored ones come after
                if ious[p, g] >= best_iou:
                    best, best_iou = g, ious[p, g]
            if best >= 0:
                taken[best] = True
                if gt_ign[best]:
                    ign[p, t] = True
                else:
                    tp[p, t] = True
                    gscore[best, t] = ps[p]
            else:
                ign[p, t] = pred_size_out[p]
    return tp, ign, gscore


def build_table(images: list[ImageEval], cls_ids: list[int] | None, size_range=(0, 1e9),
                iou_thrs=IOU_ALL, class_agnostic: bool = False) -> MatchTable:
    """Match predictions of the classes in `cls_ids` (None = agnostic: all classes merged)."""
    lo, hi = size_range
    rows_p, rows_g = [], []
    for k, im in enumerate(images):
        if class_agnostic:
            groups = [(np.ones(len(im.gt_cls), bool), np.ones(len(im.pred_cls), bool))]
        else:
            groups = [(im.gt_cls == c, im.pred_cls == c) for c in cls_ids]
        gsz = np.sqrt(np.clip(im.gt_boxes[:, 2] - im.gt_boxes[:, 0], 0, None) *
                      np.clip(im.gt_boxes[:, 3] - im.gt_boxes[:, 1], 0, None)) * im.size_scale
        psz = np.sqrt(np.clip(im.pred_boxes[:, 2] - im.pred_boxes[:, 0], 0, None) *
                      np.clip(im.pred_boxes[:, 3] - im.pred_boxes[:, 1], 0, None)) * im.size_scale
        for gm, pm in groups:
            gb, pb, ps = im.gt_boxes[gm], im.pred_boxes[pm], im.pred_scores[pm]
            g_ign = (gsz[gm] < lo) | (gsz[gm] >= hi)
            p_out = (psz[pm] < lo) | (psz[pm] >= hi)
            tp, ign, gscore = _match_one(gb, pb, ps, g_ign, p_out, iou_thrs)
            rows_p.append((ps, tp, ign, np.full(len(ps), k)))
            rows_g.append((gscore, g_ign, np.full(len(gb), k), gsz[gm]))
    T = len(iou_thrs)
    cat = lambda xs, shape: np.concatenate(xs) if xs else np.zeros(shape)
    return MatchTable(
        pred_score=cat([r[0] for r in rows_p], (0,)), pred_tp=cat([r[1] for r in rows_p], (0, T)).astype(bool),
        pred_ignore=cat([r[2] for r in rows_p], (0, T)).astype(bool), pred_img=cat([r[3] for r in rows_p], (0,)).astype(int),
        gt_match_score=cat([r[0] for r in rows_g], (0, T)), gt_ignore=cat([r[1] for r in rows_g], (0,)).astype(bool),
        gt_img=cat([r[2] for r in rows_g], (0,)).astype(int), gt_size=cat([r[3] for r in rows_g], (0,)), n_images=len(images))


def average_precision(tab: MatchTable) -> np.ndarray:
    """AP per IoU threshold (T,). NaN when there is no (non-ignored) GT."""
    n_gt = int((~tab.gt_ignore).sum())
    T = tab.pred_tp.shape[1]
    if n_gt == 0:
        return np.full(T, np.nan)
    order = np.argsort(-tab.pred_score, kind="stable")
    aps = np.zeros(T)
    for t in range(T):
        keep = ~tab.pred_ignore[order, t]
        tp = tab.pred_tp[order, t][keep]
        if len(tp) == 0:
            aps[t] = 0.0
            continue
        ctp = np.cumsum(tp)
        cfp = np.cumsum(~tp)
        rec = ctp / n_gt
        prec = ctp / np.maximum(ctp + cfp, 1e-12)
        prec = np.maximum.accumulate(prec[::-1])[::-1]  # monotone envelope
        idx = np.searchsorted(rec, REC_PTS, side="left")
        q = np.where(idx < len(prec), prec[np.minimum(idx, len(prec) - 1)], 0.0)
        aps[t] = q.mean()
    return aps


def recall_at(tab: MatchTable, conf: float, t_index: int) -> float:
    m = ~tab.gt_ignore
    if m.sum() == 0:
        return float("nan")
    return float((tab.gt_match_score[m, t_index] >= max(conf, 1e-12)).mean())


def precision_at(tab: MatchTable, conf: float, t_index: int) -> float:
    sel = (tab.pred_score >= conf) & ~tab.pred_ignore[:, t_index]
    if sel.sum() == 0:
        return float("nan")
    return float(tab.pred_tp[sel, t_index].mean())


def fp_per_image(tab: MatchTable, conf: float, t_index: int) -> float:
    sel = (tab.pred_score >= conf) & ~tab.pred_ignore[:, t_index] & ~tab.pred_tp[:, t_index]
    return float(sel.sum() / max(tab.n_images, 1))


def conf_for_recall(tab: MatchTable, target: float, t_index: int) -> float:
    """Highest confidence threshold that still gives recall >= target (0 if unreachable)."""
    m = ~tab.gt_ignore
    s = np.sort(tab.gt_match_score[m, t_index])[::-1]
    if len(s) == 0:
        return 0.0
    k = int(np.ceil(target * len(s))) - 1
    k = min(max(k, 0), len(s) - 1)
    return float(s[k]) if s[k] > 0 else 0.0


@dataclass
class EvalReport:
    rows: list[dict] = field(default_factory=list)

    def add(self, **kw):
        self.rows.append(kw)

    def frame(self):
        import pandas as pd

        return pd.DataFrame(self.rows)


def agnostic_nms(im: ImageEval, iou: float = 0.6) -> ImageEval:
    from pcbdet.infer.merge import greedy_merge

    b, s, c = greedy_merge(im.pred_boxes, im.pred_scores, im.pred_cls, thr=iou, metric="iou", mode="nms", class_agnostic=True)
    return ImageEval(im.image_id, im.source, im.gt_boxes, im.gt_cls, b, s, c, im.size_scale, im.template)


def evaluate(images: list[ImageEval], class_names: list[str], eval_classes: list[str], conf_op: float = 0.25,
             tag: dict | None = None) -> EvalReport:
    """Full breakdown: per class, class-agnostic, per size range. `conf_op` = operating threshold for
    recall/precision/FP-per-image columns (AP is threshold-free)."""
    tag = tag or {}
    rep = EvalReport()
    cid = {n: i for i, n in enumerate(class_names)}
    ev_ids = [cid[c] for c in eval_classes if c in cid]
    # keep only predictions of evaluated classes for class-wise metrics
    def restrict(im: ImageEval) -> ImageEval:
        pm = np.isin(im.pred_cls, ev_ids)
        gm = np.isin(im.gt_cls, ev_ids)
        return ImageEval(im.image_id, im.source, im.gt_boxes[gm], im.gt_cls[gm], im.pred_boxes[pm], im.pred_scores[pm],
                         im.pred_cls[pm], im.size_scale, im.template)
    imgs_r = [restrict(im) for im in images]
    agnostic_images = [agnostic_nms(im) for im in images]
    for size_name, rng in SIZE_RANGES.items():
        per_cls_ap = []
        for c in ev_ids:
            tab = build_table(imgs_r, [c], rng)
            ap = average_precision(tab)
            n_gt = int((~tab.gt_ignore).sum())
            if n_gt == 0:
                continue
            per_cls_ap.append(ap)
            rep.add(**tag, scope="class", name=class_names[c], size=size_name, n_gt=n_gt, AP10=ap[0], AP50=ap[1],
                    AP50_95=np.nanmean(ap[1:]), R50_op=recall_at(tab, conf_op, 1), R10_op=recall_at(tab, conf_op, 0),
                    P50_op=precision_at(tab, conf_op, 1), Rmax50=recall_at(tab, 1e-9, 1), Rmax10=recall_at(tab, 1e-9, 0))
        if per_cls_ap:
            a = np.array(per_cls_ap)
            rep.add(**tag, scope="mean", name="mAP(classes)", size=size_name, n_gt=None, AP10=np.nanmean(a[:, 0]),
                    AP50=np.nanmean(a[:, 1]), AP50_95=np.nanmean(a[:, 1:]))
        # class-agnostic ("is there a defect here?") with ALL predicted classes; the same defect predicted
        # under two classes is first merged (class-agnostic NMS) so it is not counted as a false alarm
        tab = build_table(agnostic_images, None, rng, class_agnostic=True)
        n_gt = int((~tab.gt_ignore).sum())
        if n_gt:
            ap = average_precision(tab)
            rep.add(**tag, scope="agnostic", name="any_defect", size=size_name, n_gt=n_gt, AP10=ap[0], AP50=ap[1],
                    AP50_95=np.nanmean(ap[1:]), R50_op=recall_at(tab, conf_op, 1), R10_op=recall_at(tab, conf_op, 0),
                    P50_op=precision_at(tab, conf_op, 1), P10_op=precision_at(tab, conf_op, 0),
                    FPimg50_op=fp_per_image(tab, conf_op, 1), FPimg10_op=fp_per_image(tab, conf_op, 0),
                    Rmax50=recall_at(tab, 1e-9, 1), Rmax10=recall_at(tab, 1e-9, 0))
    # image level: defective images flagged / clean templates falsely flagged
    flags = [(im.template, len(im.gt_boxes) > 0, (im.pred_scores >= conf_op).any()) for im in agnostic_images]
    defect_imgs = [f for t, has, f in flags if has]
    clean_imgs = [f for t, has, f in flags if (t or not has)]
    rep.add(**tag, scope="image", name="image_level", size="all", n_gt=len(defect_imgs),
            img_recall_op=float(np.mean(defect_imgs)) if defect_imgs else np.nan,
            n_clean=len(clean_imgs), clean_false_alarm_op=float(np.mean(clean_imgs)) if clean_imgs else np.nan)
    return rep
