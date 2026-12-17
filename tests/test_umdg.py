"""ETTracker UMDG baseline on the shared data."""
from test_graphx import CFG, make_case, run_graphx, A, B, C, D, E, X
from laundernet.graph.emdg import annotate_emdg, emdg_summary, ml_addresses
from laundernet.graph.graph_builder import Trackability
from laundernet.graph.graph_utils import TransferPolicy
from laundernet.graph.umdg import UMDGTracker
from conftest import T


def test_umdg_runs_on_same_data_without_depth_field():
    data, sp = make_case()
    g, meta = UMDGTracker(data, TransferPolicy(), Trackability(sp, data.activity, CFG)).run()
    annotate_emdg(g, sp)
    assert meta["tracker"] == "UMDG" and {A, C, D, E} <= ml_addresses(g)
    assert X in g                                           # no depth limit: E is processed, X reached


