"""Algorithm 2: priority tree + greedy peeling recovers a planted dense gang."""
import itertools

import numpy as np
import pytest

from laundernet.detection.dense_subgraph import detect_dense_subgraph, subgraph_stats
from laundernet.detection.priority_tree import MinPriorityTree
from laundernet.scoring.integration import SuspicionConfig, SuspicionModel
from test_suspicion import network


def test_priority_tree_ops():
    t = MinPriorityTree(np.array([5.0, 2.0, 7.0, 3.0, 9.0]))
    assert t.argmin() == (1, 2.0)
    t.remove(1)
    assert t.argmin() == (3, 3.0)
    t.update(4, -1.0)
    assert t.argmin() == (4, -1.0)
    for i in range(5):
        t.remove(i)
    assert t.empty()


def test_peeling_finds_gang_and_trajectory_is_consistent():
    df, gang = network()
    m = SuspicionModel(df, SuspicionConfig())
    res = detect_dense_subgraph(m)
    assert gang <= set(res["S_star"])
    assert len(res["S_star"]) <= len(gang) + 2
    assert res["g_best"] == pytest.approx(max(res["trajectory"]))
    # g of the returned set equals the recorded best value
    m2 = SuspicionModel(df, SuspicionConfig())
    m2.init_state(res["S_star"])
    assert m2.g() == pytest.approx(res["g_best"], rel=1e-6)


def test_greedy_is_reasonable_vs_bruteforce_on_tiny_graph():
    df, gang = network()
    small = df[df["from"].isin(list(gang) + ["0xn0", "0xn1"]) & df["to"].isin(list(gang) + ["0xn0", "0xn1"])]
    m = SuspicionModel(small, SuspicionConfig())
    best = 0.0
    for k in range(1, m.n + 1):
        for comb in itertools.combinations(m.nodes, k):
            mm = SuspicionModel(small, SuspicionConfig())
            mm.init_state(list(comb))
            best = max(best, mm.g())
    res = detect_dense_subgraph(SuspicionModel(small, SuspicionConfig()))
    b = 32.0
    assert res["g_best"] >= best * (b - 1) / b ** 2       # DenseFlow Theorem 1 lower bound


def test_subgraph_stats():
    import networkx as nx
    g = nx.MultiDiGraph([("a", "b"), ("b", "a"), ("a", "c")])
    s = subgraph_stats(g, ["a", "b"])
    assert s["nodes"] == 2 and s["edges"] == 2 and s["density"] == 1.0
