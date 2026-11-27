"""Grouped splits (by board / layout / near-duplicate cluster) and leakage checks.

Rule: every image of a group (same physical board, same DeepPCB group, same pHash cluster) goes to
ONE split only. PCB-Defect is never split: it is the external final test set.
"""
from __future__ import annotations

import collections
import random

import numpy as np

from pcbdet.data import leakage
from pcbdet.data.records import ImageRecord

SPLITS = ("train", "val", "test")


def assign_fixed(records: list[ImageRecord], test_groups: list[str], val_groups: list[str]) -> None:
    for r in records:
        r.split = "test" if r.group in test_groups else "val" if r.group in val_groups else "train"


def phash_groups(records: list[ImageRecord], hashes: np.ndarray, max_dist: int, prefix: str) -> None:
    pairs = leakage.hamming_pairs(hashes, max_dist)
    lab = leakage.clusters_from_pairs(len(records), pairs)
    for r, l in zip(records, lab):
        r.group = f"{prefix}{int(l):05d}"


def stratified_group_split(records: list[ImageRecord], fractions: dict[str, float], seed: int,
                           strata_key=lambda r: r.meta.get("prefix", "")) -> None:
    """Greedy stratified assignment of whole groups to splits.

    Each group has a count vector over (class, stratum) cells. Groups are visited from the largest
    to the smallest (ties shuffled with the seed); each goes to the split with the largest remaining
    deficit on the cells it contains, so per-class and per-stratum proportions stay close to target.
    """
    rng = random.Random(seed)
    by_group: dict[str, list[ImageRecord]] = collections.defaultdict(list)
    for r in records:
        by_group[r.group].append(r)
    cells = sorted({(b.cls, strata_key(r)) for r in records for b in r.kept_boxes()} |
                   {("__img__", strata_key(r)) for r in records})
    idx = {c: i for i, c in enumerate(cells)}

    def vec(rs: list[ImageRecord]) -> np.ndarray:
        v = np.zeros(len(cells))
        for r in rs:
            v[idx[("__img__", strata_key(r))]] += 1
            for b in r.kept_boxes():
                v[idx[(b.cls, strata_key(r))]] += 1
        return v

    groups = list(by_group)
    rng.shuffle(groups)
    groups.sort(key=lambda g: -len(by_group[g]))
    total = vec(records)
    target = {s: fractions[s] * total for s in fractions}
    current = {s: np.zeros(len(cells)) for s in fractions}
    for g in groups:
        v = vec(by_group[g])
        mask = v > 0
        best, best_need = None, -np.inf
        for s in fractions:
            need = ((target[s] - current[s])[mask] / np.maximum(total[mask], 1)).sum()
            if need > best_need:
                best, best_need = s, need
        current[best] += v
        for r in by_group[g]:
            r.split = best


def leakage_report(records: list[ImageRecord], hashes: np.ndarray | None = None, max_dist: int = 4) -> dict:
    """Checks: (1) no group in two splits, (2) near-duplicate pairs (pHash <= max_dist) across splits."""
    g2s = collections.defaultdict(set)
    for r in records:
        g2s[r.group].add(r.split)
    multi = {g: sorted(s) for g, s in g2s.items() if len(s) > 1}
    out = {"groups": len(g2s), "groups_in_several_splits": len(multi), "examples": dict(list(multi.items())[:5])}
    if hashes is not None:
        pairs = leakage.hamming_pairs(hashes, max_dist)
        cross = [(i, j, d) for i, j, d in pairs if records[i].split != records[j].split]
        out[f"cross_split_pairs_phash_le_{max_dist}"] = len(cross)
    return out
