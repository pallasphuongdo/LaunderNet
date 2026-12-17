"""Dense suspicious subgraph — thesis Algorithm 2 (DenseFlow+ Alg. 2 lines 1–10).

Require: G = (V, E) weighted directed graph
 1: S0 ← V
 2: ω ← f_i(S) for every account (Eq. 6)
 3: P ← priority tree over S with ω
 4: while S ≠ ∅:
 5:     i ← minimum-weight node in P
 6:     S ← S ∖ {i}
 7:     update P for all neighbours of i
 8:     g(S) ← Eq. (7)
10: S* ← argmax_S g(S)

Greedy peeling in the style of Charikar: every removal is O(deg · log |V|)
thanks to the incremental `SuspicionModel.remove` and the priority tree.
"""
from __future__ import annotations

import math
import time
from typing import Any, Iterable

import networkx as nx
import numpy as np

from ..scoring.integration import SuspicionModel, SuspicionRangeError
from .priority_tree import MinPriorityTree


def detect_dense_subgraph(model: SuspicionModel, initial: Iterable[str] | None = None,
                          record_trajectory: bool = True, min_size: int = 1, case: str = "",
                          check_every: int = 500) -> dict[str, Any]:
    """Greedy peeling.  Every recomputed f_i is range-checked inside `SuspicionModel.f`
    (case, iteration and |S| are attached to any violation), g(S) must stay finite,
    and the frozen reference normalisers are verified every `check_every` steps and at
    the end."""
    t0 = time.perf_counter()
    model.init_state(initial)
    n = model.n
    members = np.flatnonzero(model.S)
    f = np.full(n, math.inf)
    for i in members:
        f[i] = model.f(int(i), {"case": case, "iteration": 0, "subset_size": int(len(members))})
    tree = MinPriorityTree(f)
    size = len(members)
    total = float(np.sum(f[members])) if size else 0.0
    best_g = total / size if size else 0.0
    best_removed = 0
    removed: list[int] = []
    trajectory: list[float] = [best_g] if record_trajectory else []
    while size > 0:
        r, _ = tree.argmin()
        if r < 0:
            break
        removed.append(r)
        total -= f[r]
        f[r] = math.inf
        tree.remove(r)
        size -= 1
        ctx = {"case": case, "iteration": len(removed), "subset_size": size}
        for i in model.remove(r):
            nf = model.f(i, ctx)
            total += nf - f[i]
            f[i] = nf
            tree.update(i, nf)
        if size and len(removed) % 2000 == 0:   # periodic exact re-sum (floating-point drift)
            total = float(np.sum(f[np.isfinite(f)]))
        if check_every and len(removed) % check_every == 0:
            model.assert_normalizers_frozen()
        if size >= min_size:
            gs = total / size
            if not math.isfinite(gs):
                raise SuspicionRangeError(f"[{case}] non-finite g(S) at iteration {len(removed)}, |S|={size}")
            if record_trajectory:
                trajectory.append(gs)
            if gs > best_g:
                best_g, best_removed = gs, len(removed)
    model.assert_normalizers_frozen()
    removed_set = set(removed[:best_removed])
    s_star = [model.nodes[i] for i in members if i not in removed_set]
    return {"S_star": s_star, "g_best": best_g, "initial_size": int(len(members)), "removed_before_best": best_removed,
            "trajectory": trajectory, "peel_order": [model.nodes[i] for i in removed],
            "diagnostics": model.diagnostics_summary(),
            "runtime_seconds": round(time.perf_counter() - t0, 4)}


def subgraph_stats(g: nx.MultiDiGraph, nodes: Iterable[str]) -> dict[str, Any]:
    sub = g.subgraph(set(nodes))
    simple = nx.DiGraph(sub)
    return {"nodes": sub.number_of_nodes(), "edges": sub.number_of_edges(),
            "simple_edges": simple.number_of_edges(),
            "density": float(nx.density(simple)) if simple.number_of_nodes() > 1 else 0.0,
            "average_degree": (2.0 * simple.number_of_edges() / simple.number_of_nodes()) if simple.number_of_nodes() else 0.0}
