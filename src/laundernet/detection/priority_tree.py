"""Weighted priority tree (array-based min segment tree).

Leaves hold node weights ω_i = f_i(S); each internal node stores the minimum of
its children, so the global minimum is at the root.  `argmin` is O(1) to read
and O(log n) to locate; `update` propagates a changed leaf to the root in
O(log n) (DenseFlow §5.2 / thesis SP3).  Removed nodes are set to +inf.
"""
from __future__ import annotations

import math

import numpy as np


class MinPriorityTree:
    def __init__(self, weights: np.ndarray):
        n = len(weights)
        self.n = n
        size = 1
        while size < max(n, 1):
            size *= 2
        self.size = size
        self.val = np.full(2 * size, math.inf)
        self.arg = np.full(2 * size, -1, dtype=np.int64)
        self.val[size:size + n] = weights
        self.arg[size:size + n] = np.arange(n)
        for p in range(size - 1, 0, -1):
            self._pull(p)

    def _pull(self, p: int) -> None:
        l, r = 2 * p, 2 * p + 1
        if self.val[l] <= self.val[r]:
            self.val[p], self.arg[p] = self.val[l], self.arg[l]
        else:
            self.val[p], self.arg[p] = self.val[r], self.arg[r]

    def update(self, i: int, w: float) -> None:
        p = self.size + i
        self.val[p] = w
        p //= 2
        while p >= 1:
            self._pull(p)
            p //= 2

    def argmin(self) -> tuple[int, float]:
        return int(self.arg[1]), float(self.val[1])

    def remove(self, i: int) -> None:
        self.update(i, math.inf)

    def empty(self) -> bool:
        return not math.isfinite(self.val[1])
