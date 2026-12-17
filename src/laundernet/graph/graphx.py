"""GraphX fund tracking — thesis Algorithm 1 (LaunderNet, RP1 SP1).

Require: initial ML address set Ω_seed, SP label set Ψ_label, starting block b0
Ensure : fund-flow graph G_flow

 1: Q ← {(a0, b0, 0) | a0 ∈ Ω_seed};  G_flow ← ∅;  address_cache ← {}
 2: while Q ≠ ∅ and |addresses that entered Q| < Q_max (100,000):
 3:     dequeue (α, b, depth); Ω_α ← transfers sent by α at/after block b
 4:     if depth > max_depth: continue                 (thesis 15; RQ1 experiment 2)
 8:     Ω_α ← {τ ∈ Ω_α | τ passes the 0.01-ETH / token policy}
10:     for τ ∈ Ω_α:
11:         if τ.hash ∉ Ψ_hash:
12:             retrieve all EOA/internal/token transfers sharing τ.hash
13:             construct GraphX; merge into G_flow; Ψ_hash ← Ψ_hash ∪ {τ.hash}
14:             for α' in middle/leaf recipients of the group:
15:                 if α' ∉ Ψ_addr and isTrackable(α', address_cache):
16:                     enqueue (α', τ.block, depth+1); Ψ_addr ← Ψ_addr ∪ {α'}
22: return G_flow

Symbols of the printed algorithm (Ω, Ψ) are disambiguated as in
docs/REFERENCE_ANALYSIS.md §3.  Recipients that would be enqueued with
depth+1 > max_depth are recorded in the graph (role `beyond_depth`) but not
enqueued; Alg. 1 would skip them at line 4 anyway, so the output is identical.
"""
from __future__ import annotations

import time
from collections import Counter, deque
from typing import Any

import networkx as nx

from .graph_builder import CaseData, Trackability
from .graph_utils import FanoutFilter, TransferPolicy, recipient_patterns


def add_group(g: nx.MultiDiGraph, group: list[dict[str, Any]], group_id: str) -> int:
    """Merge one hash group (all transfer types) into the flow graph; returns edges added."""
    added = 0
    for r in group:
        if int(r.get("is_error", 0)):
            continue
        u, v = r["from"], r["to"]
        if not u or not v:
            continue
        if g.has_edge(u, v, key=r["record_id"]):
            continue
        g.add_edge(u, v, key=r["record_id"], record_id=r["record_id"], tx_hash=r["tx_hash"], tx_type=r["tx_type"],
                   **{"from": u, "to": v}, value=float(r["value"]), value_raw=str(r["value_raw"]), asset=r["asset"],
                   token_symbol=r.get("token_symbol", ""), token_decimals=int(r.get("token_decimals", -1)),
                   timestamp=int(r["timestamp"]), block_number=int(r["block_number"]),
                   is_error=0, group_id=group_id)
        added += 1
    return added


def _touch(g: nx.MultiDiGraph, a: str, **attrs: Any) -> None:
    if a not in g:
        g.add_node(a)
    for k, v in attrs.items():
        if v is not None:
            g.nodes[a][k] = v


class GraphXTracker:
    """GraphX tracker.

    Depth semantics (documented for the corrected run): the seed is hop 0.  An
    address at hop h is EXPANDED (its outgoing transfers are read) only if
    h <= max_depth; its recipients are recorded at hop h + 1.  With max_depth = 1
    the tracker expands hop 0 (seed) and hop 1 (direct recipients), so the graph
    can contain nodes up to hop 2 that are never expanded.  `meta["hops"]` reports
    the actual numbers so they can be checked against the configuration.
    """

    name = "GraphX"

    def __init__(self, data: CaseData, policy: TransferPolicy, trackability: Trackability,
                 max_depth: int = 2, max_queue: int = 100_000, fanout: FanoutFilter | None = None):
        self.data = data
        self.policy = policy
        self.track = trackability
        self.max_depth = int(max_depth)
        self.max_queue = int(max_queue)
        self.fanout = fanout or FanoutFilter(enabled=False)

    def run(self) -> tuple[nx.MultiDiGraph, dict[str, Any]]:
        t0 = time.perf_counter()
        d = self.data
        g = nx.MultiDiGraph()
        b0 = d.start_block
        Q: deque[tuple[str, int, int]] = deque((a0, b0, 0) for a0 in d.seeds)
        entered: set[str] = set(d.seeds)                 # Ψ_addr
        hashes: set[str] = set()                         # Ψ_hash
        stats: Counter = Counter()
        expanded_hops: Counter = Counter()
        fan_log: list[dict[str, Any]] = []
        t_group = 0.0
        for a0 in d.seeds:
            _touch(g, a0, role="original_ml", depth=0, is_seed=1, trackable=1, reason="seed")
        stop_reason = "queue_empty"
        while Q:
            if len(entered) >= self.max_queue:
                stop_reason = "queue_limit"
                break
            alpha, b, depth = Q.popleft()
            if depth > self.max_depth:
                stats["skipped_depth"] += 1
                continue
            if not d.has_history(alpha):
                stats["dequeued_without_history"] += 1
                _touch(g, alpha, data_status="no_history")
                continue
            stats["processed_addresses"] += 1
            expanded_hops[depth] += 1
            omega = [t for t in d.index.outgoing_after(alpha, b) if self.policy.qualifies(t)]
            stats["qualifying_transfers"] += len(omega)
            # pass 1: hash aggregation for every new hash of α
            tg = time.perf_counter()
            groups: dict[str, list[dict[str, Any]]] = {}
            patterns: dict[str, dict[str, set[str]]] = {}
            first_block: dict[str, int] = {}
            for tau in omega:
                h = tau["tx_hash"]
                if h in hashes or h in groups:
                    continue
                groups[h] = d.index.group(h)
                patterns[h] = recipient_patterns(groups[h], alpha, exclude=d.seeds)
                first_block[h] = int(tau["block_number"])
            t_group += time.perf_counter() - tg
            # fan-out / dust filter (marks, never deletes)
            filtered = self.fanout.classify(alpha, groups, patterns)
            # pass 2: merge and enqueue
            for h, group in groups.items():
                hashes.add(h)
                stats["edges_added"] += add_group(g, group, h)
                for kind in ("leaf", "middle"):
                    for a2 in patterns[h][kind]:
                        _touch(g, a2)
                        g.nodes[a2].setdefault("pattern", kind)
                        g.nodes[a2].setdefault("depth", depth + 1)
                        if a2 in entered:
                            continue
                        if a2 in filtered:
                            info = filtered[a2]
                            g.nodes[a2].update({"fanout_filtered": 1, "fanout_reason": info["reason"],
                                                "trackable": 0, "reason": "fanout_dust"})
                            continue
                        ok, reason = self.track(a2)            # isTrackable(α', address_cache)
                        g.nodes[a2]["reason"] = reason
                        g.nodes[a2]["trackable"] = int(ok)
                        if not ok:
                            stats[f"not_trackable:{reason.split(':')[0]}"] += 1
                            continue
                        if depth + 1 > self.max_depth:
                            g.nodes[a2]["beyond_depth"] = 1
                            stats["beyond_depth"] += 1
                            continue
                        Q.append((a2, first_block[h], depth + 1))
                        entered.add(a2)
                        g.nodes[a2]["depth"] = depth + 1
                        stats["enqueued"] += 1
            for a2, info in filtered.items():
                fan_log.append({"source": alpha, "recipient": a2, **{k: v for k, v in info.items() if k != "hashes"},
                                "hashes": "|".join(info["hashes"][:20])})
        node_hops = Counter(int(dd.get("depth", 0)) for _, dd in g.nodes(data=True) if str(dd.get("depth", "")) != "")
        fan_eth = float(sum(x["eth_value"] for x in fan_log))
        meta = {
            "tracker": self.name, "case": d.case, "max_depth": self.max_depth, "max_queue": self.max_queue,
            "trackability_mode": self.track.mode, "start_block": b0, "seeds": d.seeds,
            "stop_reason": stop_reason, "addresses_entered_queue": len(entered), "hash_groups": len(hashes),
            "nodes": g.number_of_nodes(), "edges": g.number_of_edges(), "stats": dict(stats),
            "hops": {"seed_hop": 0, "expanded_addresses_by_hop": {str(k): v for k, v in sorted(expanded_hops.items())},
                     "max_expanded_hop": max(expanded_hops) if expanded_hops else None,
                     "nodes_by_hop": {str(k): v for k, v in sorted(node_hops.items())},
                     "max_node_hop": max(node_hops) if node_hops else None,
                     "expansion_steps": (max(expanded_hops) + 1) if expanded_hops else 0},
            "fanout_filter": {"enabled": self.fanout.enabled, "recipients_marked": len(fan_log),
                              "eth_value_to_marked": fan_eth,
                              "transfers_to_marked": int(sum(x["transfers"] for x in fan_log)),
                              "token_transfers_to_marked": int(sum(x["token_transfers"] for x in fan_log)),
                              "by_reason": dict(Counter(x["reason"] for x in fan_log)),
                              "params": {k: getattr(self.fanout, k) for k in ("max_recipients_per_hash",
                                         "max_recipients_per_source", "min_leaf_eth", "min_leaf_stable_units",
                                         "min_leaf_token_share")}},
            "hash_grouping_seconds": round(t_group, 4),
            "runtime_seconds": round(time.perf_counter() - t0, 4),
        }
        self.fanout_log = fan_log
        return g, meta
