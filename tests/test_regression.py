"""Regression tests for the corrected run (numbers refer to the required checks 1–16).

SPD-GNN checks 14–16 live in tests/test_spd_gnn.py; the end-to-end check that GraphX
output is preserved (12) also runs in tests/test_integration.py.
"""
import numpy as np
import pandas as pd
import pytest
import yaml

from conftest import T
from laundernet.baselines.denseflow import run_dense_flow_method
from laundernet.detection.backward_search import bounded_backward_search
from laundernet.detection.dense_subgraph import detect_dense_subgraph
from laundernet.detection.max_flow import trace_laundering_paths
from laundernet.evaluation.mcr import MoneyCoverage
from laundernet.evaluation.metrics import universe_metrics
from laundernet.graph.graph_builder import CaseData, Trackability
from laundernet.graph.graph_utils import (ActivityOracle, FanoutFilter, SPLabels, TransferIndex, TransferPolicy,
                                          recipient_patterns)
from laundernet.graph.graphx import GraphXTracker
from laundernet.scoring.integration import SuspicionConfig, SuspicionModel, SuspicionRangeError

DAY = 86400


def collector_hub(n=2000, seed=1):
    """A hub receiving from many senders, half in a 2-day burst: overflowed 32^(γ-1) before the fix."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        t = 10 * DAY + rng.uniform(0, DAY) if i < n // 2 else rng.uniform(0, 300 * DAY)
        rows.append(T(f"0xs{i}", "0xhub", 1.0, ts=int(t), h=f"0x{i}"))
    gang = [f"0xg{i}" for i in range(12)]
    k = n
    for _ in range(600):
        a, b = rng.choice(gang, 2, replace=False)
        k += 1
        rows.append(T(str(a), str(b), float(rng.uniform(0.1, 5)), ts=int(rng.uniform(0, 120 * DAY)), h=f"0x{k}"))
    return pd.DataFrame(rows), set(gang)


# 1, 2, 3 ---------------------------------------------------------------------- suspicion stability
def test_1_peeling_is_numerically_stable_on_collector_hub():
    df, gang = collector_hub()
    m = SuspicionModel(df, SuspicionConfig(strict=True), label="hub")
    res = detect_dense_subgraph(m, case="regression", check_every=50)      # strict: any violation raises
    assert np.isfinite(res["g_best"]) and all(np.isfinite(res["trajectory"]))
    assert res["diagnostics"]["range_violations"] == 0 and res["diagnostics"]["nonfinite"] == 0
    assert res["g_best"] <= max(m.eta_V)                                    # f_i ≤ η_i because b^(x−3) ≤ 1
    m.init_state(None)
    g1 = detect_dense_subgraph(SuspicionModel(df, SuspicionConfig()), case="r")["g_best"]
    assert g1 == pytest.approx(res["g_best"])                               # reproducible


def test_2_normalizers_are_frozen_during_peeling():
    df, _ = collector_hub(400)
    m = SuspicionModel(df, SuspicionConfig())
    fp = m.normalizer_fingerprint()
    detect_dense_subgraph(m, check_every=10)
    assert m.normalizer_fingerprint() == fp
    m.phi_V[0] += 1.0
    with pytest.raises(SuspicionRangeError):
        m.assert_normalizers_frozen()


def test_3_components_stay_in_unit_interval_for_random_subsets():
    df, _ = collector_hub(300)
    m = SuspicionModel(df, SuspicionConfig(strict=True))
    rng = np.random.default_rng(0)
    for size in (1, 2, 5, 20, 100, m.n):
        S = rng.choice(m.nodes, size=min(size, m.n), replace=False)
        m.init_state(list(S))
        for i in range(m.n):
            a, b, g = m.components(i)
            assert 0 <= a <= 1 and 0 <= b <= 1 and 0 <= g <= 1
            assert 0 <= m.cfg.b ** m.exponent(i) <= 1
    assert (m.edge_w >= 0).all() and (m.gamma_bound > 0).all()


# 4, 5 ------------------------------------------------------------------------ fan-out filter
def _group(source, recipients, value, h="0xh", tx_type="INTERNAL"):
    return [T(source, r, value, h=h, tx_type=tx_type, rid=f"{h}:{r}") for r in recipients]


def test_4_dust_fanout_is_marked_not_deleted():
    S = "0x" + "1" * 40
    dust = [f"0x{i:040x}" for i in range(100, 160)]
    grp = _group(S, dust, 0.02)
    f = FanoutFilter(enabled=True, max_recipients_per_hash=20)
    marked = f.classify(S, {"0xh": grp}, {"0xh": recipient_patterns(grp, S)})
    assert set(marked) == set(dust) and all(v["reason"] == "hash_fanout:dust" for v in marked.values())
    # inside GraphX: recipients kept as nodes with their edges, not enqueued, not ML
    df = pd.DataFrame(grp)
    meta = pd.DataFrame([{"address": S, "mode": "full", "n_txlist": 1, "saturated": False}])
    data = CaseData("T", df, meta, TransferIndex.from_frame(df), ActivityOracle(meta), 0, [S], crawled={S})
    g, gmeta = GraphXTracker(data, TransferPolicy(), Trackability(SPLabels(), data.activity, {}), 1, fanout=f).run()
    assert g.number_of_edges() == 60 and gmeta["fanout_filter"]["recipients_marked"] == 60
    assert all(g.nodes[d]["reason"] == "fanout_dust" for d in dust)
    assert gmeta["fanout_filter"]["eth_value_to_marked"] == pytest.approx(1.2)


def test_5_legitimate_high_value_and_forwarding_recipients_keep_propagating():
    S = "0x" + "1" * 40
    big = [f"0x{i:040x}" for i in range(200, 240)]
    grp = _group(S, big, 5.0)                                               # real value: not dust
    f = FanoutFilter(enabled=True, max_recipients_per_hash=20)
    assert f.classify(S, {"0xh": grp}, {"0xh": recipient_patterns(grp, S)}) == {}
    relay = "0x" + "9" * 40
    grp2 = _group(S, big, 0.02, h="0xh2") + [T(S, relay, 0.05, h="0xh2", rid="r1"), T(relay, big[0], 0.01, h="0xh2", rid="r2")]
    marked = f.classify(S, {"0xh2": grp2}, {"0xh2": recipient_patterns(grp2, S)})
    assert relay not in marked                                              # middle recipient forwards funds
    stable = "0x" + "5" * 40
    fs = FanoutFilter(enabled=True, max_recipients_per_hash=20, stablecoins={stable: "USDT"})
    tok = [T(S, r, 500, h="0xh3", tx_type="TOKEN", asset=stable, dec=6, rid=f"t{r}") for r in big]
    assert fs.classify(S, {"0xh3": tok}, {"0xh3": recipient_patterns(tok, S)}) == {}   # 500 USDT each: kept


# 6, 7 ------------------------------------------------------------------------ MCR
def test_6_7_mcr_bounded_and_repeated_paths_do_not_inflate():
    s, a, b = "0x" + "1" * 40, "0x" + "2" * 40, "0x" + "3" * 40
    rows = [T(s, a, 10, h="0xs")] + [T(a if i % 2 == 0 else b, b if i % 2 == 0 else a, 10, h=f"0xc{i}") for i in range(50)]
    mc = MoneyCoverage(pd.DataFrame(rows), [s], stolen_eth=10)
    r = mc.evaluate({a, b})
    assert r["A_raw_eth"] == pytest.approx(500.0) and r["A_unique_eth"] == pytest.approx(10.0)
    assert 0 <= r["mcr"] <= 1 and 0 <= r["mcr_seed_scope"] <= 1


# 8, 9 ------------------------------------------------------------------------ bookkeeping
def test_8_9_tp_never_exceeds_truth_in_universe_with_mixed_case_addresses():
    upper = "0x" + "AB" * 20
    U = {upper.lower(), "0x" + "1" * 40}
    m = universe_metrics({upper}, {upper.lower(), "0x" + "f" * 40}, U)
    assert m["tp"] == 1 and m["tp"] <= m["ground_truth_in_input_graph"] and m["fn_missing_data"] == 1


# 10 ---------------------------------------------------------------------------- DenseFlow vs DenseFlow+
def test_10_denseflow_and_plus_have_distinct_verified_execution_paths():
    rng = np.random.default_rng(3)
    rows, k = [], 0
    gang, normal = [f"0xg{i}" for i in range(20)], [f"0xn{i}" for i in range(150)]
    for _ in range(1500):
        a, b = rng.choice(gang, 2, replace=False); k += 1
        rows.append(T(str(a), str(b), float(rng.uniform(0.1, 5)), ts=int(rng.uniform(0, 150 * DAY)), h=f"0x{k}"))
    for _ in range(1500):
        a, b = rng.choice(normal, 2, replace=False); k += 1
        rows.append(T(str(a), str(b), float(rng.uniform(0.01, 2)), ts=int(rng.uniform(0, 150 * DAY)), h=f"0x{k}"))
    df = pd.DataFrame(rows)
    cfg = {"strict": True}
    d = run_dense_flow_method(df, ["0xg0"], cfg, {}, "DenseFlow", "r")
    p = run_dense_flow_method(df, ["0xg0"], cfg, {}, "DenseFlow+", "r")
    assert d["execution_log"]["burst_algorithm"] == "multiburst" and not d["execution_log"]["gini_score_weighting"]
    assert p["execution_log"]["burst_algorithm"] == "txspike" and p["execution_log"]["gini_score_weighting"]
    assert p["execution_log"]["edges_with_score_weight"] > 0 and d["execution_log"]["edges_with_score_weight"] == 0
    assert d["execution_log"]["phi_V_total"] != pytest.approx(p["execution_log"]["phi_V_total"])


# 11 ---------------------------------------------------------------------------- depth = 1
def test_11_graphx_never_expands_beyond_configured_depth(project_root):
    assert yaml.safe_load((project_root / "configs" / "graphx.yaml").read_text())["max_depth"] == 1
    chain = [f"0x{i:040x}" for i in range(1, 7)]
    rows = [T(chain[i], chain[i + 1], 5.0, ts=10 + i, h=f"0x{i}") for i in range(5)]
    df = pd.DataFrame(rows)
    meta = pd.DataFrame([{"address": a, "mode": "probe", "n_txlist": 2, "saturated": False} for a in chain])
    data = CaseData("T", df, meta, TransferIndex.from_frame(df), ActivityOracle(meta), 0, [chain[0]], crawled=set(chain))
    g, m = GraphXTracker(data, TransferPolicy(), Trackability(SPLabels(), data.activity, {}), max_depth=1).run()
    assert m["hops"]["max_expanded_hop"] == 1 and m["hops"]["max_node_hop"] == 2
    assert set(g.nodes()) == set(chain[:3])                       # seed (hop 0), hop 1, hop 2; chain[3:] never reached
    assert g.out_degree(chain[2]) == 0


# 13 ---------------------------------------------------------------------------- provenance
def test_13_flow_and_backward_search_preserve_provenance_and_depth_bound():
    s, a, b, src = "0x" + "1" * 40, "0x" + "2" * 40, "0x" + "3" * 40, "0x" + "4" * 40
    df = pd.DataFrame([T(s, a, 5, h="0xa"), T(a, b, 4, h="0xb"), T(src, a, 2, h="0xc"), T("0x" + "5" * 40, src, 2, h="0xd")])
    flow = trace_laundering_paths(df, [a, b], [s], {})
    assert {h["tx_hash"] for p in flow["paths"] for h in p["hops"]} <= {"0xa", "0xb"}
    bw = bounded_backward_search(df, {a, b}, max_depth=1)
    assert bw["max_hop"] == 1 and set(bw["added"]) == {s, src}            # depth 1: the sender of src is NOT added
    assert bw["added"][src]["first_tx_hash"] == "0xc"
    assert len({p["record_id"] for p in bw["paths"]}) == len(bw["paths"])  # no transfer counted twice
