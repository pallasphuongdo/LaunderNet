"""SP-Graph (ETTracker Alg. 2): depth grows only at ML nodes; features F0-F30."""
import networkx as nx
import numpy as np
import pandas as pd
import pytest

from conftest import T
from laundernet.sp.sp_graph import FEATURE_NAMES, backward_sp_graph_nodes, compute_node_features, make_sp_graph


def chain():
    # m3 -> m2 -> s1 -> m1 -> root   (m = ML, s = SP)
    g = nx.MultiDiGraph()
    for u, v in [("m3", "m2"), ("m2", "s1"), ("s1", "m1"), ("m1", "root"), ("x", "m3")]:
        g.add_edge(u, v)
    return g


def test_depth_increments_only_on_ml_nodes():
    g = chain()
    is_ml = lambda a: a.startswith("m")
    nodes, trunc = backward_sp_graph_nodes(g, "root", 2, is_ml)
    # m1 (d=1) -> s1 (SP, still d=1) -> m2 (d=2, stop expanding)
    assert nodes == ["root", "m1", "s1", "m2"] and not trunc
    nodes3, _ = backward_sp_graph_nodes(g, "root", 3, is_ml)
    assert "m3" in nodes3 and "x" not in nodes3


def test_max_nodes_truncation_is_reported():
    g = nx.MultiDiGraph()
    for i in range(50):
        g.add_edge(f"m{i}", "root")
    nodes, trunc = backward_sp_graph_nodes(g, "root", 2, lambda a: True, max_nodes=10)
    assert len(nodes) == 10 and trunc


def test_features_31_and_values():
    a, b, usdt = "0x" + "a" * 40, "0x" + "b" * 40, "0xusdt"
    df = pd.DataFrame([T(a, b, 2.0, ts=0, h="h1"), T(a, b, 3.0, ts=86400 * 10, h="h2"),
                       T(b, a, 50, ts=86400, h="h3", tx_type="TOKEN", asset=usdt, dec=6)])
    f = compute_node_features(df, [a, b], {a: True}, {usdt: "USDT"})
    assert len(FEATURE_NAMES) == 31 and f[a].shape == (31,)
    raw = np.expm1(f[a])
    assert raw[0] == pytest.approx(2) and raw[3] == pytest.approx(2) and raw[4] == pytest.approx(10.0, rel=1e-5)      # EOA count, out-degree, lifecycle days
    assert raw[18 + 2] == pytest.approx(5.0, rel=1e-5)                                  # EOA outflow
    assert raw[27] == pytest.approx(1) and raw[28] == pytest.approx(50, rel=1e-5) and raw[29] == pytest.approx(1)     # stablecoin features
    assert raw[30] == 1 and np.expm1(f[b])[30] == 0


def test_make_sp_graph_labels_and_edges():
    g = chain()
    lab = {"m1": 0, "m2": 0, "m3": 0, "s1": 1, "root": 1}
    sp = make_sp_graph("c", g, "root", 2, lambda a: lab.get(a, -1), {})
    assert sp.root_label == 1 and sp.nodes[0] == "root" and sp.edge_index.shape[0] == 2
    assert list(sp.y) == [1, 0, 1, 0] and sp.x.shape == (4, 31)
