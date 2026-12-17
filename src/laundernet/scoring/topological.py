"""Topological suspicion (thesis RP1 SP2-i, Eq. 1; DenseFlow Eq. 1).

    α_i(S) = Σ_{(j,i)∈E, j∈S} e_ji  /  Σ_{(k,i)∈E, k∈V} e_ki

e_ji = number of transfers from j to i (frequency).  α measures how much of an
account's incoming activity comes from the suspicious subset.

The thesis also lists node degree, average (local) clustering coefficient and
graph density as inputs of the topological analysis (Finding 1).  They are
computed here as traceable pre-features and reported next to α; the score
itself follows Eq. (1) exactly.
"""
from __future__ import annotations

from typing import Any, Iterable

import networkx as nx


def alpha(in_from_s: float, in_total: float) -> float:
    return float(in_from_s) / float(in_total) if in_total > 0 else 0.0


def structural_features(g: nx.MultiDiGraph, subset: Iterable[str] | None = None) -> dict[str, Any]:
    """Degree, local clustering, average clustering and density (whole graph and subset)."""
    simple = nx.Graph()
    simple.add_nodes_from(g.nodes())
    simple.add_edges_from((u, v) for u, v in g.edges() if u != v)
    clustering = nx.clustering(simple)
    deg = dict(g.degree())
    out: dict[str, Any] = {
        "node_degree": deg,
        "local_clustering": clustering,
        "average_clustering": float(sum(clustering.values()) / max(len(clustering), 1)),
        "density": float(nx.density(nx.DiGraph(g))) if g.number_of_nodes() > 1 else 0.0,
    }
    if subset is not None:
        sub = nx.DiGraph(g.subgraph(set(subset)))
        out["subset_density"] = float(nx.density(sub)) if sub.number_of_nodes() > 1 else 0.0
        sc = [clustering[a] for a in sub.nodes()]
        out["subset_average_clustering"] = float(sum(sc) / max(len(sc), 1))
    return out
