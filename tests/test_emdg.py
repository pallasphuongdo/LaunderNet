"""EMDG roles, edge-type preservation, transfer policy."""
from test_graphx import CFG, make_case, run_graphx, A, B, C, D, E, X
from laundernet.graph.emdg import annotate_emdg, emdg_summary, ml_addresses
from laundernet.graph.graph_builder import Trackability
from laundernet.graph.graph_utils import TransferPolicy
from laundernet.graph.umdg import UMDGTracker
from conftest import T


def test_emdg_summary_and_token_policy():
    g, _, _ = run_graphx()
    s = emdg_summary(g)
    assert s["roles"]["original_ml"] == 1 and s["edge_types"]["INTERNAL"] == 2 and s["labeled_sp_addresses"] == 2
    pol = TransferPolicy(stablecoins={"0xusdt": "USDT"})
    assert not pol.qualifies(T(A, B, 5.0, tx_type="TOKEN", asset="0xusdt", dec=6))
    assert pol.qualifies(T(A, B, 15.0, tx_type="TOKEN", asset="0xusdt", dec=6))
    assert pol.qualifies(T(A, B, 0.001, tx_type="TOKEN", asset="0xother", dec=18))   # never compared with 0.01 ETH
    assert not TransferPolicy(other_tokens="drop").qualifies(T(A, B, 3, tx_type="TOKEN", asset="0xother"))
    assert not pol.qualifies(T(A, B, 5.0, err=1))
