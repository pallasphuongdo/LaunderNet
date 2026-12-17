"""Maximum-flow laundering path tracing — thesis Algorithm 3.

Require: G = (V, E) weighted directed transaction graph, suspicious gang set S*,
         known source account v0
 1: for each v ∈ S*:
 2:     l ← max flow between v0 and v in G
 3:     L ← L ∪ {l}
 5: F ← nodes in L
 6: M ← S* ∪ F
 7: return M, L

Capacities are transaction amounts (ETH transfers, integer units of
`capacity_unit_eth` because OR-Tools needs int64).  Each transfer record is its
own arc, so every unit of flow can be traced back to concrete transaction
hashes.  Flow conservation and capacity constraints are verified for every
solved target.  Multiple seeds are joined by a super-source with unbounded arcs.
"""
from __future__ import annotations

import time
from collections import defaultdict
from typing import Any, Iterable

import numpy as np
import pandas as pd

SUPER_SOURCE = "__super_source__"


def _build_arcs(edges: pd.DataFrame, unit: float, types: Iterable[str], exclude_failed: bool):
    e = edges[edges["tx_type"].isin(list(types))]
    if exclude_failed and "is_error" in e.columns:
        e = e[e["is_error"].astype(int) == 0]
    e = e[(e["from"] != e["to"]) & (e["value"].astype(float) > 0)]
    caps = np.floor(e["value"].astype(float).to_numpy() / unit + 0.5).astype(np.int64)
    keep = caps > 0
    e = e[keep]
    return e.reset_index(drop=True), caps[keep]


class FlowTracer:
    def __init__(self, edges: pd.DataFrame, sources: list[str], unit: float = 1e-9,
                 types: Iterable[str] = ("EOA", "INTERNAL"), exclude_failed: bool = True, solver: str = "ortools"):
        self.unit = unit
        self.e, caps = _build_arcs(edges, unit, types, exclude_failed)
        nodes = sorted(set(self.e["from"]) | set(self.e["to"]) | set(sources))
        if len(sources) > 1:
            nodes.append(SUPER_SOURCE)
        self.nodes = nodes
        self.idx = {a: i for i, a in enumerate(nodes)}
        self.tail = self.e["from"].map(self.idx).to_numpy(np.int64)
        self.head = self.e["to"].map(self.idx).to_numpy(np.int64)
        self.caps = caps
        if len(sources) > 1:
            big = int(caps.sum()) + 1
            self.tail = np.concatenate([self.tail, np.full(len(sources), self.idx[SUPER_SOURCE])])
            self.head = np.concatenate([self.head, [self.idx[s] for s in sources]])
            self.caps = np.concatenate([self.caps, np.full(len(sources), big, dtype=np.int64)])
            self.source = self.idx[SUPER_SOURCE]
        else:
            self.source = self.idx[sources[0]]
        self.n_real_arcs = len(self.e)
        self.solver_name = solver
        self._smf = None
        if solver == "ortools":
            try:
                from ortools.graph.python import max_flow

                smf = max_flow.SimpleMaxFlow()
                smf.add_arcs_with_capacity(self.tail, self.head, self.caps)
                self._smf = smf
            except Exception:  # pragma: no cover - OR-Tools missing
                self.solver_name = "networkx"

    # ------------------------------------------------------------------ solving
    def _solve(self, t: int) -> tuple[int, np.ndarray]:
        if self._smf is not None:
            status = self._smf.solve(self.source, t)
            if status != self._smf.OPTIMAL:
                raise RuntimeError(f"OR-Tools max-flow status {status}")
            flows = np.asarray(self._smf.flows(np.arange(len(self.caps))), dtype=np.int64)
            return int(self._smf.optimal_flow()), flows
        import networkx as nx

        g = nx.DiGraph()
        pair_arcs: dict[tuple[int, int], list[int]] = defaultdict(list)
        for k, (u, v, c) in enumerate(zip(self.tail, self.head, self.caps)):
            pair_arcs[(int(u), int(v))].append(k)
            if g.has_edge(u, v):
                g[u][v]["capacity"] += int(c)
            else:
                g.add_edge(int(u), int(v), capacity=int(c))
        if self.source not in g or t not in g:
            return 0, np.zeros(len(self.caps), dtype=np.int64)
        val, fd = nx.maximum_flow(g, self.source, t)
        flows = np.zeros(len(self.caps), dtype=np.int64)
        for (u, v), arcs in pair_arcs.items():
            rem = int(fd.get(u, {}).get(v, 0))
            for k in arcs:                      # assign aggregated flow back to records greedily
                take = min(rem, int(self.caps[k]))
                flows[k] = take
                rem -= take
        return int(val), flows

    def verify(self, flows: np.ndarray, t: int) -> dict[str, Any]:
        cap_ok = bool(np.all((flows >= 0) & (flows <= self.caps)))
        bal = np.zeros(len(self.nodes), dtype=np.int64)
        np.add.at(bal, self.head, flows)
        np.subtract.at(bal, self.tail, flows)
        inner = np.ones(len(self.nodes), dtype=bool)
        inner[[self.source, t]] = False
        cons_ok = bool(np.all(bal[inner] == 0))
        return {"capacity_constraint": cap_ok, "flow_conservation": cons_ok,
                "source_outflow_units": int(-bal[self.source]), "sink_inflow_units": int(bal[t])}

    def decompose(self, flows: np.ndarray, t: int, max_paths: int = 50) -> list[dict[str, Any]]:
        """Split the arc flows into source→sink paths (largest bottleneck first)."""
        rem = flows.copy()
        out_arcs: dict[int, list[int]] = defaultdict(list)
        for k in np.flatnonzero(rem > 0):
            out_arcs[int(self.tail[k])].append(int(k))
        paths = []
        for _ in range(max_paths):
            stack = [(self.source, [])]
            seen = {self.source}
            found = None
            while stack and found is None:
                node, arcs = stack.pop()
                for k in sorted(out_arcs.get(node, []), key=lambda a: -rem[a]):
                    if rem[k] <= 0:
                        continue
                    nxt = int(self.head[k])
                    if nxt == t:
                        found = arcs + [k]
                        break
                    if nxt not in seen:
                        seen.add(nxt)
                        stack.append((nxt, arcs + [k]))
            if found is None:
                break
            bottleneck = int(min(rem[k] for k in found))
            for k in found:
                rem[k] -= bottleneck
            hops = []
            for k in found:
                if k >= self.n_real_arcs:
                    continue  # super-source arc
                rec = self.e.iloc[k]
                hops.append({"from": rec["from"], "to": rec["to"], "tx_hash": rec["tx_hash"],
                             "record_id": rec.get("record_id", ""), "tx_type": rec["tx_type"],
                             "timestamp": int(rec["timestamp"]), "capacity_eth": float(rec["value"]),
                             "flow_eth": bottleneck * self.unit})
            paths.append({"flow_eth": bottleneck * self.unit, "hops": hops,
                          "addresses": [hops[0]["from"]] + [h["to"] for h in hops] if hops else []})
        return paths

    def trace(self, targets: Iterable[str], max_paths: int = 50) -> dict[str, Any]:
        t0 = time.perf_counter()
        F: set[str] = set()
        L: list[dict[str, Any]] = []
        per_target = []
        violations = 0
        for v in targets:
            if v not in self.idx or self.idx[v] == self.source:
                per_target.append({"target": v, "max_flow_eth": 0.0, "reachable": False})
                continue
            t = self.idx[v]
            val, flows = self._solve(t)
            chk = self.verify(flows, t)
            if not (chk["capacity_constraint"] and chk["flow_conservation"]):
                violations += 1
            if val > 0:
                pos = np.flatnonzero(flows > 0)
                for k in pos:
                    F.add(self.nodes[int(self.tail[k])])
                    F.add(self.nodes[int(self.head[k])])
                for p in self.decompose(flows, t, max_paths):
                    L.append({"target": v, **p})
            per_target.append({"target": v, "max_flow_eth": val * self.unit, "reachable": val > 0,
                               "arcs_with_flow": int((flows > 0).sum()), **chk})
        F.discard(SUPER_SOURCE)
        return {"F": sorted(F), "paths": L, "per_target": per_target, "constraint_violations": violations,
                "solver": self.solver_name, "runtime_seconds": round(time.perf_counter() - t0, 4)}


def joint_max_flow(tracer: FlowTracer, targets: Iterable[str]) -> float:
    """Max flow from the source to ALL targets at once (super-sink) = estimated illicit fund flow.

    Unlike the sum of per-target flows, shared upstream capacity is counted once.
    """
    tids = [tracer.idx[v] for v in targets if v in tracer.idx and tracer.idx[v] != tracer.source]
    if not tids:
        return 0.0
    sink = len(tracer.nodes)
    big = int(tracer.caps.sum()) + 1
    tail = np.concatenate([tracer.tail, np.array(tids, dtype=np.int64)])
    head = np.concatenate([tracer.head, np.full(len(tids), sink, dtype=np.int64)])
    caps = np.concatenate([tracer.caps, np.full(len(tids), big, dtype=np.int64)])
    try:
        from ortools.graph.python import max_flow

        smf = max_flow.SimpleMaxFlow()
        smf.add_arcs_with_capacity(tail, head, caps)
        if smf.solve(tracer.source, sink) != smf.OPTIMAL:
            raise RuntimeError("max-flow not optimal")
        return smf.optimal_flow() * tracer.unit
    except ImportError:  # pragma: no cover
        import networkx as nx

        g = nx.DiGraph()
        for u, v, c in zip(tail, head, caps):
            if g.has_edge(int(u), int(v)):
                g[int(u)][int(v)]["capacity"] += int(c)
            else:
                g.add_edge(int(u), int(v), capacity=int(c))
        return nx.maximum_flow_value(g, tracer.source, sink) * tracer.unit


def trace_laundering_paths(edges: pd.DataFrame, s_star: Iterable[str], sources: list[str], cfg: dict[str, Any]) -> dict[str, Any]:
    mf = cfg.get("max_flow", cfg)
    tracer = FlowTracer(edges, list(sources), unit=float(mf.get("capacity_unit_eth", 1e-9)),
                        types=mf.get("edge_types", ["EOA", "INTERNAL"]),
                        exclude_failed=bool(mf.get("exclude_failed", True)), solver=str(mf.get("solver", "ortools")))
    s_star = list(s_star)
    res = tracer.trace(s_star, int(mf.get("max_paths_per_target", 50)))
    M = sorted(set(s_star) | set(res["F"]))
    res.update({"S_star": s_star, "M": M,
                "sum_per_target_max_flow_eth": float(sum(p["max_flow_eth"] for p in res["per_target"])),
                "estimated_illicit_flow_eth": float(joint_max_flow(tracer, s_star))})
    return res
