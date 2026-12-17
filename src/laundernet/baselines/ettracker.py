"""ETTracker baseline (Wu et al., ESWA'26) on the shared normalized dataset.

Default = the paper's RQ1 setting "ETTracker (w/o SPD-GNN)": UMDG tracking with
the T_a > 1000 heuristic for unlabeled SPs.  `use_spd_gnn=True` feeds SPD-GNN
predictions into isTrackable ("full ETTracker").  Its output is the ML address
set of the UMDG fund-flow graph; ETTracker has no suspicion/dense/flow stage.
"""
from __future__ import annotations

from typing import Any

from ..graph.emdg import annotate_emdg, emdg_summary, ml_addresses, sp_addresses
from ..graph.graph_builder import CaseData, Trackability
from ..graph.graph_utils import SPLabels, TransferPolicy
from ..graph.umdg import UMDGTracker


def run_ettracker(data: CaseData, sp: SPLabels, policy: TransferPolicy, graphx_cfg: dict[str, Any],
                  umdg_cfg: dict[str, Any], predictions: dict[str, float] | None = None,
                  threshold: float = 0.5) -> dict[str, Any]:
    use_spd = bool(umdg_cfg.get("use_spd_gnn", False)) and predictions is not None
    track = Trackability(sp, data.activity, graphx_cfg, mode="spd" if use_spd else "heuristic",
                         predictions=predictions, threshold=threshold)
    g, meta = UMDGTracker(data, policy, track, int(umdg_cfg.get("max_queue_addresses", 100000))).run()
    annotate_emdg(g, sp)   # role labelling only, for comparable counting
    return {"graph": g, "meta": meta, "summary": emdg_summary(g), "ml": ml_addresses(g), "sp": sp_addresses(g)}
