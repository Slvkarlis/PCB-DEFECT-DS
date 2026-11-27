"""Near-duplicate detection with perceptual hashes (leakage control between splits).

A perceptual hash (pHash) summarises the low-frequency content of an image in 64 bits.
Two crops of the same board region give hashes that differ by only a few bits (Hamming distance),
even after re-encoding or slight shifts. We use it to (1) group near-identical images so that they
always land in the same split and (2) verify that no train/test pair is a near-duplicate.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import imagehash
import numpy as np
from PIL import Image


def phash_file(path: str, hash_size: int = 8) -> np.ndarray:
    with Image.open(path) as im:
        h = imagehash.phash(im.convert("L"), hash_size=hash_size)
    return np.asarray(h.hash, dtype=bool).ravel()


def phash_many(paths: list[str], workers: int = 8, hash_size: int = 8) -> np.ndarray:
    with ThreadPoolExecutor(workers) as ex:
        hs = list(ex.map(lambda p: phash_file(p, hash_size), paths))
    return np.stack(hs) if hs else np.zeros((0, hash_size * hash_size), bool)


def hamming_pairs(h: np.ndarray, max_dist: int, block: int = 2048) -> list[tuple[int, int, int]]:
    """All pairs (i<j) with Hamming distance <= max_dist. O(N^2/2) with bit packing, fine for ~10k."""
    packed = np.packbits(h, axis=1)  # (N, 8) uint8
    n = len(packed)
    pairs = []
    lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    for s in range(0, n, block):
        a = packed[s:s + block]
        d = lut[a[:, None, :] ^ packed[None, :, :]].sum(-1)  # (b, N)
        ii, jj = np.nonzero(d <= max_dist)
        for i, j in zip(ii + s, jj):
            if i < j:
                pairs.append((int(i), int(j), int(d[i - s, j])))
    return pairs


class UnionFind:
    def __init__(self, n: int):
        self.p = list(range(n))

    def find(self, x: int) -> int:
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def clusters_from_pairs(n: int, pairs: list[tuple[int, int, int]]) -> np.ndarray:
    uf = UnionFind(n)
    for i, j, _ in pairs:
        uf.union(i, j)
    return np.array([uf.find(i) for i in range(n)])
