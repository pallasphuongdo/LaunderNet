"""SP-Graph construction (ETTracker Alg. 2 / thesis RP1 SP1) and node features F0–F30.

SP-Graph of a root r (labeled SP / ML address in training, unlabeled candidate
at inference):
  1. backward BFS over G_flow from r;
  2. depth increases only when the predecessor is an ML address; SP (and other
     non-ML) addresses are traversed without changing depth;
  3. stop expanding once a path holds n ML addresses (n = backward_depth);
  4. induced subgraph of all visited nodes + node features.

Node features (ETTracker Table 2), computed from the shared normalized transfers
of the case (log1p-scaled):
  F0–F17  for each of EOA / INTERNAL / TOKEN: total count, frequency (per day of
          lifecycle), in-degree, out-degree, lifecycle (days), distinct counterparties
  F18–F26 for each type: total value, inflow, outflow
  F27–F29 stablecoin: transfer count, amount, number of distinct stablecoins
  F30     is smart contract (eth_getCode)
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

import networkx as nx
import numpy as np
import pandas as pd

TYPES = ("EOA", "INTERNAL", "TOKEN")
FEATURE_NAMES = (
    [f"{t}_{k}" for t in TYPES for k in ("count", "frequency", "in_degree", "out_degree", "lifecycle_days", "counterparties")]
    + [f"{t}_{k}" for t in TYPES for k in ("total_value", "inflow", "outflow")]
    + ["stable_count", "stable_amount", "stable_types", "is_contract"]
)
assert len(FEATURE_NAMES) == 31


def compute_node_features(transfers: pd.DataFrame, addresses: Iterable[str], is_contract: dict[str, Any],
                          stablecoins: dict[str, str]) -> dict[str, np.ndarray]:
    """Return {address: float32[31]} (log1p-scaled) for the requested addresses."""
    addrs = set(addresses)
    feats: dict[str, np.ndarray] = {a: np.zeros(31, dtype=np.float64) for a in addrs}
    if len(transfers) == 0 or not addrs:
        return {a: v.astype(np.float32) for a, v in feats.items()}
    df = transfers[(transfers["is_error"] == 0) & (transfers["from"].isin(addrs) | transfers["to"].isin(addrs))]
    out = df.assign(addr=df["from"], other=df["to"], direction="out")
    inc = df.assign(addr=df["to"], other=df["from"], direction="in")
    long = pd.concat([out, inc], ignore_index=True)
    long = long[long["addr"].isin(addrs)]
    for ti, t in enumerate(TYPES):
        sub = long[long["tx_type"] == t]
        if sub.empty:
            continue
        g = sub.groupby("addr")
        cnt = g.size()
        first, last = g["timestamp"].min(), g["timestamp"].max()
        life = ((last - first) / 86400.0).clip(lower=0)
        indeg = sub[sub["direction"] == "in"].groupby("addr").size()
        outdeg = sub[sub["direction"] == "out"].groupby("addr").size()
        cps = g["other"].nunique()
        inval = sub[sub["direction"] == "in"].groupby("addr")["value"].sum()
        outval = sub[sub["direction"] == "out"].groupby("addr")["value"].sum()
        for a in cnt.index:
            v = feats[a]
            c = float(cnt[a])
            lf = float(life[a])
            v[ti * 6 + 0] = c
            v[ti * 6 + 1] = c / max(lf, 1.0)
            v[ti * 6 + 2] = float(indeg.get(a, 0))
            v[ti * 6 + 3] = float(outdeg.get(a, 0))
            v[ti * 6 + 4] = lf
            v[ti * 6 + 5] = float(cps[a])
            iv, ov = float(inval.get(a, 0.0)), float(outval.get(a, 0.0))
            v[18 + ti * 3 + 0] = iv + ov
            v[18 + ti * 3 + 1] = iv
            v[18 + ti * 3 + 2] = ov
    st = long[(long["tx_type"] == "TOKEN") & (long["asset"].isin(set(stablecoins)))]
    if not st.empty:
        g = st.groupby("addr")
        for a, c in g.size().items():
            feats[a][27] = float(c)
        for a, s in g["value"].sum().items():
            feats[a][28] = float(s)
        for a, n in g["asset"].nunique().items():
            feats[a][29] = float(n)
    for a in addrs:
        feats[a][30] = 1.0 if str(is_contract.get(a, "")).lower() in ("1", "true") or is_contract.get(a) is True else 0.0
    return {a: np.log1p(np.clip(v, 0, None)).astype(np.float32) for a, v in feats.items()}


def backward_sp_graph_nodes(g: nx.MultiDiGraph, root: str, n: int, is_ml: Callable[[str], bool],
                            max_nodes: int = 5000) -> tuple[list[str], bool]:
    """ETTracker Alg. 2 lines 1–11. Returns (visited nodes in BFS order, truncated?)."""
    Q: deque[tuple[str, int]] = deque([(root, 0)])
    visited: list[str] = []
    seen: set[str] = set()
    truncated = False
    while Q:
        v, d = Q.popleft()
        if v in seen:
            continue
        seen.add(v)
        visited.append(v)
        if len(visited) >= max_nodes:
            truncated = True
            break
        if d < n:
            for u in g.predecessors(v):
                if u not in seen:
                    Q.append((u, d + 1 if is_ml(u) else d))
    return visited, truncated


@dataclass
class SPGraph:
    case: str
    root: str
    nodes: list[str]
    edge_index: np.ndarray                # [2, E] int64, local indices
    x: np.ndarray                         # [N, 31] float32
    y: np.ndarray                         # [N] int64: 1 SP, 0 ML, -1 unlabeled
    root_label: int                       # -1 at inference
    truncated: bool = False
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"case": self.case, "root": self.root, "nodes": self.nodes, "edge_index": self.edge_index,
                "x": self.x, "y": self.y, "root_label": self.root_label, "truncated": self.truncated, "meta": self.meta}


def make_sp_graph(case: str, g: nx.MultiDiGraph, root: str, n: int, label_of: Callable[[str], int],
                  feats: dict[str, np.ndarray], max_nodes: int = 5000, root_label: int | None = None) -> SPGraph:
    nodes, trunc = backward_sp_graph_nodes(g, root, n, lambda a: label_of(a) == 0, max_nodes)
    idx = {a: i for i, a in enumerate(nodes)}
    sub = g.subgraph(nodes)
    pairs = sorted({(idx[u], idx[v]) for u, v in sub.edges() if u != v})
    ei = np.array(pairs, dtype=np.int64).T if pairs else np.zeros((2, 0), dtype=np.int64)
    x = np.stack([feats.get(a, np.zeros(31, dtype=np.float32)) for a in nodes]).astype(np.float32)
    y = np.array([label_of(a) for a in nodes], dtype=np.int64)
    rl = label_of(root) if root_label is None else root_label
    return SPGraph(case, root, nodes, ei, x, y, rl, trunc, {"n": n})
