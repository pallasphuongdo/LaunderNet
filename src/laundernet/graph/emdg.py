"""Enhanced Unified Multi-Edge Directed Graph (EMDG) — thesis RP1 SP1.

The EMDG is the GraphX fund-flow graph enriched with:
  * node roles: original_ml, intermediate_ml, leaf_ml, known_sp, predicted_sp,
    heuristic_sp, high_activity, fanout_dust (non-propagating dust recipient), other
  * SP category (CEX, DEX, CrossChain, Token, Mixer, NFT, Others) and name
  * terminal SP flag (terminal category, or SP that received funds and sent none)
  * laundering stage: placement (original account), layering (intermediate ML
    accounts and SP intermediaries), integration (terminal SPs)
Edges are untouched transfer records: one edge per EOA / internal / token
transfer, keyed by record_id, carrying hash, type, amount, asset, timestamp
and block.  Different transfer types of one hash are never collapsed.
"""
from __future__ import annotations

from collections import Counter
from typing import Any

import networkx as nx

from .graph_utils import SPLabels

ML_ROLES = ("original_ml", "intermediate_ml", "leaf_ml")


def truthy(v: Any) -> bool:
    """Robust boolean for attributes that may come back from CSV as 1, 1.0, "1", True."""
    if isinstance(v, str):
        return v.strip().lower() in ("1", "1.0", "true", "yes")
    try:
        return bool(v) and v == v  # NaN-safe
    except Exception:
        return False
SP_ROLES = ("known_sp", "predicted_sp", "heuristic_sp")


def annotate_emdg(g: nx.MultiDiGraph, sp: SPLabels) -> nx.MultiDiGraph:
    for a, d in g.nodes(data=True):
        reason = str(d.get("reason", ""))
        cat = sp.category(a)
        if truthy(d.get("is_seed")):
            role = "original_ml"
        elif cat is not None:
            role = "known_sp"
        elif reason in ("spd_sp",):
            role = "predicted_sp"
        elif reason.startswith("heuristic_sp"):
            role = "heuristic_sp"
        elif reason == "high_activity_omitted":
            role = "high_activity"
        elif reason == "fanout_dust" or truthy(d.get("fanout_filtered")):
            role = "fanout_dust"          # non-propagating; transfers kept as evidence
        elif truthy(d.get("trackable")):
            sends = any(ed.get("tx_type") for _, _, ed in g.out_edges(a, data=True))
            role = "intermediate_ml" if sends else "leaf_ml"
        else:
            role = "other"
        d["role"] = role
        if cat is not None:
            d["sp_category"] = cat
            d["sp_name"] = sp.names.get(a, "")
        if role in SP_ROLES:
            terminal = sp.is_terminal(a) or g.out_degree(a) == 0
            d["terminal_sp"] = int(terminal)
            d["stage"] = "integration" if terminal else "layering"
        elif role == "original_ml":
            d["stage"] = "placement"
        elif role in ("intermediate_ml", "leaf_ml"):
            d["stage"] = "layering"
        else:
            d["stage"] = ""
    return g


def emdg_summary(g: nx.MultiDiGraph) -> dict[str, Any]:
    roles = Counter(d.get("role", "other") for _, d in g.nodes(data=True))
    etypes = Counter(d.get("tx_type") for _, _, d in g.edges(data=True))
    cats = Counter(d.get("sp_category") for _, d in g.nodes(data=True) if d.get("role") in SP_ROLES and d.get("sp_category"))
    ml = [a for a, d in g.nodes(data=True) if d.get("role") in ML_ROLES]
    sp_nodes = [a for a, d in g.nodes(data=True) if d.get("role") in SP_ROLES]
    terminal = [a for a, d in g.nodes(data=True) if truthy(d.get("terminal_sp"))]
    hashes = {d.get("tx_hash") for _, _, d in g.edges(data=True)}
    multi_type_hashes = Counter()
    by_hash: dict[str, set] = {}
    for _, _, d in g.edges(data=True):
        by_hash.setdefault(d.get("tx_hash"), set()).add(d.get("tx_type"))
    for types in by_hash.values():
        multi_type_hashes[len(types)] += 1
    return {
        "nodes": g.number_of_nodes(), "edges": g.number_of_edges(), "roles": dict(roles),
        "edge_types": dict(etypes), "sp_categories": dict(cats), "ml_addresses": len(ml),
        "ml_transactions": g.number_of_edges(), "sp_addresses": len(sp_nodes),
        "labeled_sp_addresses": roles.get("known_sp", 0), "predicted_sp_addresses": roles.get("predicted_sp", 0),
        "terminal_sp_addresses": len(terminal), "unique_hashes": len(hashes),
        "hashes_by_number_of_transfer_types": {str(k): v for k, v in sorted(multi_type_hashes.items())},
    }


def ml_addresses(g: nx.MultiDiGraph) -> set[str]:
    return {a for a, d in g.nodes(data=True) if d.get("role") in ML_ROLES}


def sp_addresses(g: nx.MultiDiGraph) -> set[str]:
    return {a for a, d in g.nodes(data=True) if d.get("role") in SP_ROLES}
