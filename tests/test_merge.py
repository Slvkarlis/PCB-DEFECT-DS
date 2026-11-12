import numpy as np

from pcbdet.infer.merge import greedy_merge


def test_half_box_is_merged_into_full_box():
    full = [100, 100, 140, 130]
    half = [120, 100, 140, 130]  # right half of the same defect, seen by the neighbouring tile
    b, s, c = greedy_merge(np.array([full, half], float), np.array([0.9, 0.6]), np.array([2, 2]), thr=0.5, metric="ios", mode="nmm")
    assert len(b) == 1 and np.allclose(b[0], full) and s[0] == 0.9


def test_two_halves_become_one_union_box():
    left = [100, 100, 125, 130]
    right = [118, 100, 140, 130]
    b, s, c = greedy_merge(np.array([left, right], float), np.array([0.7, 0.8]), np.array([1, 1]), thr=0.2, metric="ios", mode="nmm")
    assert len(b) == 1 and np.allclose(b[0], [100, 100, 140, 130])


def test_distinct_defects_and_classes_are_kept():
    a = [0, 0, 10, 10]
    far = [50, 50, 60, 60]
    b, s, c = greedy_merge(np.array([a, far, a], float), np.array([0.9, 0.8, 0.7]), np.array([0, 0, 1]), thr=0.5)
    assert len(b) == 3  # far box kept; same box but another class kept (class-wise merging)
