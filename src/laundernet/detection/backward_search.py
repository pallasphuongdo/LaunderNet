"""Bounded backward search — thesis Algorithm 5 (plaintext form; the FHE layer
belongs to RQ2 and is not implemented here).

Require: transaction graph G, gang set V_gang (dense-subgraph output), D_max
 1: N_discovered ← V_gang;  P_laundering ← ∅
 2: for d = 1 … D_max:
 3:     N_next ← ∅
 4:     for each v ∈ N_discovered:
 5:         for each transaction T with T.dest = v:
 6:             N_next ← N_next ∪ {T.source};  P_laundering ← P_laundering ∪ {T}
 7:     N_discovered ← N_next
 8: return P_laundering

Implementation notes
* D_max is the experiment's one-layer setting (`backward_search.max_depth: 1`);
  `run_backward_search` refuses D_max larger than the configured GraphX depth.
* Only qualifying transfers are used (same 0.01-ETH / token policy as GraphX);
  failed transfers never count.
* Every transfer is recorded once (record_id) and every address once, at the
  first hop where it is reached, with its discovering transfer(s).
* Sources are NOT labelled as laundering accounts: the caller records them as
  "backward_added" with provenance; SP-labelled sources are reported separately.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Callable, Iterable

import pandas as pd


def bounded_backward_search(transfers: pd.DataFrame, gang: Iterable[str], max_depth: int,
                            qualifies: Callable[[dict[str, Any]], bool] | None = None) -> dict[str, Any]:
    if max_depth < 0:
        raise ValueError("max_depth must be >= 0")
    t = transfers[(transfers["from"] != transfers["to"])]
    if "is_error" in t.columns:
        t = t[t["is_error"].astype(int) == 0]
    rows = t.to_dict("records")
    if qualifies is not None:
        rows = [r for r in rows if qualifies(r)]
    into: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        into[r["to"]].append(r)
    gang = set(gang)
    discovered = set(gang)
    frontier = set(gang)
    seen_records: set[str] = set()
    paths: list[dict[str, Any]] = []
    added: dict[str, dict[str, Any]] = {}
    for d in range(1, max_depth + 1):
        nxt: set[str] = set()
        for v in sorted(frontier):
            for r in into.get(v, []):
                rid = r.get("record_id") or f"{r['tx_hash']}:{r['from']}:{r['to']}"
                if rid in seen_records:
                    continue
                seen_records.add(rid)
                paths.append({"hop": d, "source": r["from"], "dest": v, "tx_hash": r["tx_hash"], "record_id": rid,
                              "tx_type": r["tx_type"], "asset": r.get("asset", "ETH"), "value": float(r["value"]),
                              "timestamp": int(r["timestamp"])})
                s = r["from"]
                if s not in discovered:
                    nxt.add(s)
                    added[s] = {"hop": d, "first_dest": v, "first_tx_hash": r["tx_hash"], "transfers": 0}
                if s in added:
                    added[s]["transfers"] += 1
        discovered |= nxt
        frontier = nxt
        if not frontier:
            break
    max_hop = max((p["hop"] for p in paths), default=0)
    assert max_hop <= max_depth, "backward search exceeded its depth bound"
    return {"added": added, "paths": paths, "max_hop": max_hop, "max_depth": max_depth,
            "gang_size": len(gang)}
