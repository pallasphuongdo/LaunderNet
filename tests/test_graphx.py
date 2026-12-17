"""GraphX (thesis Alg. 1), UMDG (ETTracker Alg. 1) and EMDG on hand-made data."""
import pandas as pd
import pytest

from conftest import T
from laundernet.graph.emdg import annotate_emdg, emdg_summary, ml_addresses
from laundernet.graph.graph_builder import CaseData, Trackability
from laundernet.graph.graph_utils import ActivityOracle, SPLabels, TransferIndex, TransferPolicy, recipient_patterns
from laundernet.graph.graphx import GraphXTracker
from laundernet.graph.umdg import UMDGTracker

S, A, B, C, D, E, R, W, X, H = (f"0x{c * 40}" for c in "123456789a")
DEX, CEX = "0x" + "d" * 40, "0x" + "e" * 40
CFG = {"trackability": {"low_activity_max": 5, "spd_candidate_max": 20, "heuristic_sp_min": 10}}


def make_case(extra=()):
    rows = [
        T(S, A, 5.0, ts=10, h="0xh1"),
        T(S, B, 0.005, ts=11, h="0xh2"),                                  # below 0.01 ETH -> filtered
        T(S, R, 3.0, ts=12, h="0xh3"), T(R, C, 1.0, ts=12, h="0xh3", tx_type="INTERNAL", rid="I:h3:1"),
        T(R, D, 2.0, ts=12, h="0xh3", tx_type="INTERNAL", rid="I:h3:2"),  # fan-out inside one hash
        T(A, E, 4.0, ts=20, h="0xh4"),                                    # depth 2
        T(E, X, 3.0, ts=30, h="0xh5"),                                    # depth 3 (beyond max_depth=2)
        T(A, DEX, 0.5, ts=21, h="0xh6"),                                  # labeled SP
        T(C, CEX, 1.0, ts=22, h="0xh7"),
        T(D, H, 1.0, ts=23, h="0xh8"),                                    # high-activity recipient
        *extra,
    ]
    df = pd.DataFrame(rows)
    meta = pd.DataFrame([{"address": a, "mode": "probe", "n_txlist": 3, "n_txlistinternal": 0, "n_tokentx": 0,
                          "saturated": False} for a in (S, A, C, D, E, R)] +
                        [{"address": H, "mode": "probe", "n_txlist": 51, "saturated": True}])
    data = CaseData("Test", df, meta, TransferIndex.from_frame(df), ActivityOracle(meta), 0, [S],
                    crawled={S, A, C, D, E, R}, saturated={H})
    sp = SPLabels({DEX: "DEX", CEX: "CEX"}, terminal_categories=["CEX"])
    return data, sp


def run_graphx(max_depth=2, mode="heuristic", preds=None):
    data, sp = make_case()
    track = Trackability(sp, data.activity, CFG, mode=mode, predictions=preds)
    g, meta = GraphXTracker(data, TransferPolicy(), track, max_depth=max_depth).run()
    return annotate_emdg(g, sp), meta, sp


def test_recipient_patterns_leaf_and_middle():
    grp = [T(S, R, 3.0), T(R, C, 1.0, tx_type="INTERNAL", rid="i1"), T(R, D, 1.0, tx_type="INTERNAL", rid="i2")]
    p = recipient_patterns(grp, S)
    assert p["leaf"] == {C, D} and p["middle"] == {R}      # R keeps 1 ETH -> middle


def test_threshold_and_hash_aggregation():
    g, meta, _ = run_graphx()
    assert B not in g, "0.005 ETH transfer must be filtered"
    types = {d["tx_type"] for _, _, d in g.edges(data=True) if d["tx_hash"] == "0xh3"}
    assert types == {"EOA", "INTERNAL"}, "transfers sharing a hash are integrated, types preserved"
    assert {C, D} <= ml_addresses(g)                         # reached through the R contract's internal transfers


def test_depth_limit_and_beyond_depth():
    g, meta, _ = run_graphx(max_depth=2)
    # E (depth 2) is processed; its recipient X enters G_flow at depth 3 but is never expanded
    assert g.nodes[E]["depth"] == 2 and g.nodes[X].get("beyond_depth") == 1 and g.out_degree(X) == 0
    g1, meta1, _ = run_graphx(max_depth=1)
    assert g1.nodes[E].get("beyond_depth") == 1 and meta1["stats"]["beyond_depth"] >= 1
    assert meta1["stats"]["processed_addresses"] < meta["stats"]["processed_addresses"]


def test_sp_termination_and_high_activity():
    g, meta, _ = run_graphx()
    assert g.nodes[DEX]["role"] == "known_sp" and g.nodes[CEX]["terminal_sp"] == 1
    assert g.nodes[H]["role"] == "high_activity"
    assert all(u != DEX for u, _ in g.out_edges(DEX)) or g.out_degree(DEX) == 0   # never expanded


def test_spd_predictions_feed_back_into_tracking():
    data, sp = make_case()
    data.activity.counts[C] = (12, False)                   # candidate range 5..20
    track_h = Trackability(sp, data.activity, CFG, mode="heuristic")
    assert track_h(C) == (False, "heuristic_sp")            # 12 > 10
    track_s = Trackability(sp, data.activity, CFG, mode="spd", predictions={C: 0.1}, threshold=0.5)
    assert track_s(C) == (True, "spd_non_sp")
    track_s2 = Trackability(sp, data.activity, CFG, mode="spd", predictions={C: 0.9}, threshold=0.5)
    assert track_s2(C) == (False, "spd_sp")
    g, _ = GraphXTracker(data, TransferPolicy(), track_s2).run()
    annotate_emdg(g, sp)
    assert g.nodes[C]["role"] == "predicted_sp"


def test_queue_limit_terminates():
    data, sp = make_case()
    g, meta = GraphXTracker(data, TransferPolicy(), Trackability(sp, data.activity, CFG), max_queue=2).run()
    assert meta["stop_reason"] == "queue_limit"


