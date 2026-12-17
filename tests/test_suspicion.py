"""Topological / temporal / monetary suspicion, integration, incremental updates."""
import math

import numpy as np
import pandas as pd
import pytest

from conftest import T
from laundernet.scoring.integration import SuspicionConfig, SuspicionModel
from laundernet.scoring.monetary import balance_factor, kl_smoothed, window_ratings
from laundernet.scoring.temporal import burst_edge_weights, gini_segment_score, month_scores, txspike
from laundernet.scoring.topological import alpha, structural_features

DAY = 86400


def test_alpha_eq1():
    assert alpha(3, 4) == 0.75 and alpha(0, 0) == 0.0


def test_gini_score_late_vs_early_concentration():
    d = 8
    late = np.zeros(d); late[-1] = 10
    early = np.zeros(d); early[0] = 10
    uniform = np.ones(d)
    assert gini_segment_score(late) == pytest.approx((d - 1) / d)
    assert gini_segment_score(early) == pytest.approx(-(d - 1) / d)
    assert gini_segment_score(uniform) == pytest.approx(0.0)
    assert gini_segment_score(np.zeros(d)) == 0.0          # no activity -> 0, no division by zero


def test_month_scores_split_by_month():
    ts = np.array([0, 1 * DAY, 29 * DAY, 31 * DAY])
    sc = month_scores(ts, np.ones(4), 0, 30 * DAY, 4)
    assert set(sc) == {0, 1}


def test_txspike_finds_planted_burst():
    rng = np.random.default_rng(0)
    ts = np.r_[rng.uniform(0, 100 * DAY, 60), rng.uniform(50 * DAY, 51 * DAY, 40)]
    amt = np.r_[np.full(60, 0.1), np.full(40, 5.0)]
    bursts = txspike(ts, amt)
    b = bursts[0]
    assert b.delta > 0 and b.start <= 50 * DAY and b.t_p >= 51 * DAY   # burst interval covers the planted window
    assert b.t_p - b.start < 30 * DAY
    w = burst_edge_weights(ts, bursts)
    assert w[60:].mean() > w[:60].mean()
    assert txspike(np.array([1.0]), np.array([1.0])) == []


def test_ratings_kl_balance_safeguards():
    ts = np.array([0, DAY, 10 * DAY], dtype=float)
    r = window_ratings(ts, np.array([1.0, 1.0, 2.0]), 0, 30 * DAY, 2 * DAY)
    assert np.allclose(r, [0.5, 0.5, 0.5])
    assert kl_smoothed([0, 0, 5], [5, 0, 0]) > 0 and math.isfinite(kl_smoothed([0, 0], [0, 0]))
    assert balance_factor(0, 0) == 1.0 and balance_factor(9, 0) == pytest.approx(0.1)


def network():
    rows = []
    gang = [f"0xg{i}" for i in range(4)]
    k = 0
    for rep in range(6):
        for a in gang:
            for b in gang:
                if a != b:
                    k += 1
                    rows.append(T(a, b, 2.0, ts=10 * DAY + k * 600, h=f"0x{k}"))
    for i in range(12):
        rows.append(T(f"0xn{i}", f"0xn{(i + 1) % 12}", 0.5, ts=i * 3 * DAY, h=f"0xn{i}"))
        rows.append(T(f"0xn{i}", gang[i % 4], 0.2, ts=i * 3 * DAY + 5, h=f"0xc{i}"))
    return pd.DataFrame(rows), set(gang)


def test_incremental_removal_matches_recomputation():
    df, gang = network()
    cfg = SuspicionConfig()
    m = SuspicionModel(df, cfg)
    m.init_state(None)
    for r in ("0xn3", "0xg1", "0xn7"):
        m.remove(m.idx[r])
    fresh = SuspicionModel(df, cfg)
    fresh.init_state(m.S.copy())
    for i in np.flatnonzero(m.S):
        assert m.f(int(i)) == pytest.approx(fresh.f(int(i)), rel=1e-9)
        assert m.components(int(i)) == pytest.approx(fresh.components(int(i)), rel=1e-9)


def test_heist_scores_higher_and_traceable():
    df, gang = network()
    m = SuspicionModel(df, SuspicionConfig())
    m.init_state(gang)
    t = m.score_table()
    assert t[t.address.isin(gang)]["alpha"].mean() > t[~t.address.isin(gang)]["alpha"].mean()
    assert set(t.columns) >= {"eta_S", "eta_V", "phi_S", "phi_V", "bal", "kl", "gamma", "f", "rank"}
    assert t["beta"].between(0, 1).all()


def test_exponential_fusion_and_ablation_offset():
    df, gang = network()
    full = SuspicionModel(df, SuspicionConfig()); full.init_state(gang)
    i = full.idx["0xg0"]
    a, b, g = full.components(i)
    assert full.f(i) == pytest.approx(full.eta_S[i] * 32 ** (a + b + g - 3))
    only_a = SuspicionModel(df, SuspicionConfig(use_beta=False, use_gamma=False)); only_a.init_state(gang)
    assert only_a.f(i) == pytest.approx(full.eta_S[i] * 32 ** (a - 1))


def test_structural_features():
    df, gang = network()
    import networkx as nx
    g = nx.MultiDiGraph()
    for r in df.to_dict("records"):
        g.add_edge(r["from"], r["to"])
    sf = structural_features(g, gang)
    assert sf["subset_density"] == pytest.approx(1.0) and sf["subset_average_clustering"] > sf["average_clustering"]
