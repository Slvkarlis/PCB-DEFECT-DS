"""Cross-check our AP implementation against pycocotools on random data."""
import numpy as np

from pcbdet.eval.detection import ImageEval, average_precision, build_table, recall_at


def _random_dataset(seed=0, n_img=40, n_cls=3):
    rng = np.random.default_rng(seed)
    images = []
    for i in range(n_img):
        ng = rng.integers(0, 6)
        g = rng.uniform(0, 500, (ng, 2))
        wh = rng.uniform(8, 120, (ng, 2))
        gb = np.concatenate([g, g + wh], 1)
        gc = rng.integers(0, n_cls, ng)
        # predictions: jittered GTs + random boxes
        pb = gb + rng.normal(0, 6, gb.shape)
        pb = np.concatenate([np.minimum(pb[:, :2], pb[:, 2:] - 1), np.maximum(pb[:, 2:], pb[:, :2] + 1)], 1)
        ps = rng.uniform(0.2, 1.0, ng)
        pc = np.where(rng.uniform(size=ng) < 0.85, gc, rng.integers(0, n_cls, ng))
        nr = rng.integers(0, 5)
        r = rng.uniform(0, 500, (nr, 2))
        rb = np.concatenate([r, r + rng.uniform(8, 120, (nr, 2))], 1)
        pb = np.concatenate([pb, rb])
        ps = np.concatenate([ps, rng.uniform(0, 0.9, nr)])
        pc = np.concatenate([pc, rng.integers(0, n_cls, nr)])
        images.append(ImageEval(str(i), "x", gb, gc, pb, ps, pc))
    return images


def _coco_ap(images, n_cls):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    gt = {"images": [], "annotations": [], "categories": [{"id": c + 1, "name": str(c)} for c in range(n_cls)]}
    dt = []
    aid = 1
    for k, im in enumerate(images):
        gt["images"].append({"id": k, "width": 1000, "height": 1000})
        for b, c in zip(im.gt_boxes, im.gt_cls):
            w, h = b[2] - b[0], b[3] - b[1]
            gt["annotations"].append({"id": aid, "image_id": k, "category_id": int(c) + 1, "bbox": [b[0], b[1], w, h],
                                      "area": w * h, "iscrowd": 0})
            aid += 1
        for b, s, c in zip(im.pred_boxes, im.pred_scores, im.pred_cls):
            dt.append({"image_id": k, "category_id": int(c) + 1, "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]], "score": float(s)})
    cg = COCO()
    cg.dataset = gt
    cg.createIndex()
    cd = cg.loadRes(dt)
    e = COCOeval(cg, cd, "bbox")
    e.params.maxDets = [1000, 1000, 1000]
    e.params.areaRng = [[0, 1e10]] * 4
    e.evaluate()
    e.accumulate()
    p = e.eval["precision"][:, :, :, 0, -1]  # T,R,K
    per_cls = [np.mean(p[:, :, k][p[:, :, k] > -1]) for k in range(n_cls)]
    ap50 = [np.mean(p[0, :, k][p[0, :, k] > -1]) for k in range(n_cls)]
    return np.array(per_cls), np.array(ap50)


def test_ap_matches_pycocotools():
    images = _random_dataset()
    coco_5095, coco_50 = _coco_ap(images, 3)
    for c in range(3):
        ap = average_precision(build_table(images, [c]))
        assert abs(ap[1] - coco_50[c]) < 0.01, (c, ap[1], coco_50[c])
        assert abs(np.mean(ap[1:]) - coco_5095[c]) < 0.01, (c, np.mean(ap[1:]), coco_5095[c])


def test_recall_threshold_consistency():
    images = _random_dataset(1)
    tab = build_table(images, [0])
    assert recall_at(tab, 0.0, 1) >= recall_at(tab, 0.5, 1) >= recall_at(tab, 0.99, 1)
