import numpy as np

from pcbdet.anomaly.metrics import image_auroc, pixel_auroc, pro_auc


def _data(seed=0):
    rng = np.random.default_rng(seed)
    masks, perfect, noise = [], [], []
    for i in range(6):
        m = np.zeros((64, 64), np.uint8)
        if i % 2:
            y, x = rng.integers(5, 50, 2)
            m[y:y + 6, x:x + 9] = 1
        masks.append(m)
        perfect.append(m.astype(np.float32) + rng.uniform(0, 0.01, m.shape).astype(np.float32))
        noise.append(rng.uniform(0, 1, m.shape).astype(np.float32))
    return masks, perfect, noise


def test_pro_perfect_and_random():
    masks, perfect, noise = _data()
    assert pro_auc(perfect, masks) > 0.98
    assert pro_auc(noise, masks) < 0.3
    assert pixel_auroc(perfect, masks) > 0.99


def test_image_auroc():
    assert image_auroc(np.array([0.1, 0.2, 0.9, 0.8]), np.array([0, 0, 1, 1])) == 1.0
