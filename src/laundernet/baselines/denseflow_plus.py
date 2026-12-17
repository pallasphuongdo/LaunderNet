"""DenseFlow+ baseline (Wu, Yu, Lin et al., 'From Shadows to Light').

Same input network as the DenseFlow baseline.  The two published extensions
that change the computation are both executed (and logged in
`denseflowplus_execution_log.json`): TxSpike burst detection (Alg. 1, restart
at the minimum after each peak, instead of MultiBurst's first rise) and the
Gini-type monthly account score weighting Φ (Eqs. 5–7).  Note: for an account
active in a single month the score weight is constant and cancels in
β = Φ_S/Φ_V, so the two methods can legitimately coincide on short-lived cases.
Algorithm 2 of the paper = dense subgraph + max-flow, identical to LaunderNet's
SP3 — the difference to LaunderNet is the input graph (no GraphX/EMDG, no
SP-aware termination, no SPD-GNN) and that M is not filtered by SP roles.
"""
from __future__ import annotations

from typing import Any

import pandas as pd

from .denseflow import run_dense_flow_method


def run_denseflow_plus(transfers: pd.DataFrame, seeds: list[str], susp_cfg: dict[str, Any], dense_cfg: dict[str, Any],
                       case: str = "") -> dict[str, Any]:
    return run_dense_flow_method(transfers, seeds, susp_cfg, dense_cfg, "DenseFlow+", case)
