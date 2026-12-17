"""DenseFlow baseline (Lin et al., WWW'24).

Input: the case's downstream ETH transaction network (EOA + internal ETH
transfers of the shared normalized dataset) — the analogue of DenseFlow's
XBlockFlow-collected transaction data.  Metric: Eqs. (1)–(9) of the paper —
α (topology), β with MultiBurst bursts and WITHOUT the Gini account score,
γ = bal·KL of the 2-day ratings, exponential fusion, greedy peeling with a
priority tree, then OR-Tools max-flow from the source.  DenseFlow is not
SP-aware, so its M is reported as is.
"""
from __future__ import annotations

from typing import Any

import pandas as pd

from ..detection.dense_subgraph import detect_dense_subgraph
from ..detection.max_flow import trace_laundering_paths
from ..scoring.integration import SuspicionConfig, SuspicionModel

BASELINE_EDGE_TYPES = ("EOA", "INTERNAL")


def downstream_network(transfers: pd.DataFrame) -> pd.DataFrame:
    t = transfers[transfers["tx_type"].isin(BASELINE_EDGE_TYPES)]
    return t[(t["is_error"].astype(int) == 0) & (t["from"] != t["to"])].drop_duplicates("record_id")


METHODS = {
    # name: (burst algorithm, Gini-type account-score weighting) — the two published differences
    "DenseFlow": ("multiburst", False),   # WWW'24 Eq. 3: MultiBurst, Φ = Σ k·Δa Σ I(t∈[t_o,t_p])
    "DenseFlow+": ("txspike", True),      # extension: TxSpike (Alg. 1) + SCORE weighting (Eqs. 5–7)
}


def run_dense_flow_method(transfers: pd.DataFrame, seeds: list[str], susp_cfg: dict[str, Any],
                          dense_cfg: dict[str, Any], method: str, case: str = "") -> dict[str, Any]:
    burst, gini = METHODS[method]
    edges = downstream_network(transfers)
    cfg = SuspicionConfig.from_config(susp_cfg, gini_weight=gini, burst_algorithm=burst,
                                      amount_types=BASELINE_EDGE_TYPES, topology_types=BASELINE_EDGE_TYPES)
    model = SuspicionModel(edges, cfg, label=f"{case}/{method}")
    ds = detect_dense_subgraph(model, record_trajectory=False, case=case)
    flow = trace_laundering_paths(edges, ds["S_star"], seeds, dense_cfg)
    log = {"method": method, "case": case, "burst_algorithm": burst, "gini_score_weighting": gini,
           "network_nodes": model.n, "network_edges": int(len(edges)),
           "nodes_with_bursts": model.diagnostics["nodes_with_bursts"],
           "total_bursts": int(sum(len(b) for b in model.node_bursts.values())),
           "edges_with_score_weight": model.diagnostics["edges_with_score_weight"],
           "phi_V_total": float(model.phi_V.sum()), "suspicion_diagnostics": ds["diagnostics"],
           "S_star_size": len(ds["S_star"]), "g_best": ds["g_best"]}
    return {"S_star": ds["S_star"], "g_best": ds["g_best"], "M": flow["M"], "flow": flow,
            "network_nodes": model.n, "network_edges": int(len(edges)), "execution_log": log,
            "dense_runtime_seconds": ds["runtime_seconds"], "flow_runtime_seconds": flow["runtime_seconds"]}


def run_denseflow(transfers: pd.DataFrame, seeds: list[str], susp_cfg: dict[str, Any], dense_cfg: dict[str, Any],
                  case: str = "") -> dict[str, Any]:
    return run_dense_flow_method(transfers, seeds, susp_cfg, dense_cfg, "DenseFlow", case)
