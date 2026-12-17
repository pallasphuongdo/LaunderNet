"""UMDG-based fund tracking — ETTracker baseline (Wu et al., ESWA'26, Algorithm 1).

Require: initial ML address set, SP label set, starting block b0
 1: Q ← {(α0, b0)};  G_flow ← ∅
 2: while Q ≠ ∅ and |inflow(Q)| < Ψ:
 3:     dequeue (α, b); extract transfers of α after b
 4:     for each τ:
 5:         if τ.hash not processed:
 6:             retrieve all related transfers (τe, τi, τt)
 7:             construct UMDG; merge into G_flow; mark τ.hash
 8:             for α' in middle/leaf recipients:
 9:                 if α' not yet queued and isTrackable(α'):
10:                     enqueue (α', τ.block)
16: return G_flow

Differences from GraphX are intentional and come from the papers: no depth field
in the queue (P1 has none), no SPD-GNN feedback in the RQ1 "w/o SPD-GNN"
setting (heuristic T_a > 1000), and no EMDG / suspicion stages afterwards.
The shared crawl horizon still bounds the data: addresses beyond it have no
history and are counted as `dequeued_without_history`.
"""
from __future__ import annotations

import time
from collections import Counter, deque
from typing import Any

import networkx as nx

from .graph_builder import CaseData, Trackability
from .graph_utils import TransferPolicy, recipient_patterns
from .graphx import _touch, add_group


class UMDGTracker:
    name = "UMDG"

    def __init__(self, data: CaseData, policy: TransferPolicy, trackability: Trackability, max_queue: int = 100_000):
        self.data = data
        self.policy = policy
        self.track = trackability
        self.max_queue = int(max_queue)

    def run(self) -> tuple[nx.MultiDiGraph, dict[str, Any]]:
        t0 = time.perf_counter()
        d = self.data
        g = nx.MultiDiGraph()
        Q: deque[tuple[str, int]] = deque((a0, d.start_block) for a0 in d.seeds)
        queued: set[str] = set(d.seeds)
        processed: set[str] = set()
        stats: Counter = Counter()
        for a0 in d.seeds:
            _touch(g, a0, role="original_ml", is_seed=1, trackable=1, reason="seed")
        stop = "queue_empty"
        while Q:
            if len(queued) >= self.max_queue:
                stop = "inflow_limit"
                break
            alpha, b = Q.popleft()
            if not d.has_history(alpha):
                stats["dequeued_without_history"] += 1
                _touch(g, alpha, data_status="no_history")
                continue
            stats["processed_addresses"] += 1
            for tau in d.index.outgoing_after(alpha, b):
                if not self.policy.qualifies(tau):
                    continue
                h = tau["tx_hash"]
                if h in processed:
                    continue
                processed.add(h)
                group = d.index.group(h)
                stats["edges_added"] += add_group(g, group, h)
                pats = recipient_patterns(group, alpha, exclude=d.seeds)
                for kind in ("leaf", "middle"):
                    for a2 in pats[kind]:
                        _touch(g, a2)
                        g.nodes[a2].setdefault("pattern", kind)
                        if a2 in queued:
                            continue
                        ok, reason = self.track(a2)
                        g.nodes[a2]["reason"] = reason
                        g.nodes[a2]["trackable"] = int(ok)
                        if ok:
                            Q.append((a2, int(tau["block_number"])))
                            queued.add(a2)
                            stats["enqueued"] += 1
                        else:
                            stats[f"not_trackable:{reason.split(':')[0]}"] += 1
        meta = {"tracker": self.name, "case": d.case, "max_queue": self.max_queue,
                "trackability_mode": self.track.mode, "start_block": d.start_block, "seeds": d.seeds,
                "stop_reason": stop, "addresses_entered_queue": len(queued), "umdg_count": len(processed),
                "nodes": g.number_of_nodes(), "edges": g.number_of_edges(), "stats": dict(stats),
                "runtime_seconds": round(time.perf_counter() - t0, 4)}
        return g, meta
