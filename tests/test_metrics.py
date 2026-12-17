"""Precision / Recall / F1 with explicit universes, corrected MCR, expansion with Reference A/B."""
import pandas as pd
import pytest

from conftest import T
from laundernet.evaluation.expansion_rate import expansion_rate
from laundernet.evaluation.mcr import MoneyCoverage, money_coverage_ratio
from laundernet.evaluation.metrics import normalize_address, normalize_set, prf, universe_metrics

A = [f"0x{i:040x}" for i in range(1, 10)]


def test_prf_and_zero_denominators():
    m = prf({"a", "b", "c"}, {"b", "c", "d", "e"})
    assert (m["tp"], m["fp"], m["fn"]) == (2, 1, 2)
    assert m["precision"] == pytest.approx(2 / 3) and m["recall"] == pytest.approx(0.5)
    empty = prf(set(), {"a"})
    assert empty["precision"] is None and empty["recall"] == 0.0 and empty["f1"] is None


def test_address_normalization():
    assert normalize_address(" 0xABCDEF0000000000000000000000000000000001 ") == "0xabcdef0000000000000000000000000000000001"
    assert normalize_address("0x123") is None and normalize_address(None) is None
    s, st = normalize_set(["0x" + "A" * 40, "0x" + "a" * 40, "bad"])
    assert s == {"0x" + "a" * 40} and st == {"invalid": 1, "duplicates": 1}


def test_universe_metrics_split_false_negatives():
    U = set(A[:6])
    truth = {A[0], A[1], A[7]}                      # A[7] never occurs in the input data
    m = universe_metrics({A[0], A[2]}, truth, U)
    assert m["tp"] == 1 and m["ground_truth_in_input_graph"] == 2 and m["fn_missing_data"] == 1
    assert m["fn_algorithm"] == 1 and m["recall_end_to_end"] == pytest.approx(1 / 3)
    assert m["recall_available"] == pytest.approx(1 / 2)
    with pytest.raises(AssertionError):
        universe_metrics({A[8]}, truth, U)          # predictions must come from the input universe


def net():
    s, a, b, c = A[0], A[1], A[2], A[3]
    return pd.DataFrame([T(s, a, 10, h="0x1"), T(a, b, 10, h="0x2"), T(b, a, 10, h="0x3"), T(a, b, 10, h="0x4"),
                         T(b, c, 10, h="0x5"), T(s, c, 5, h="0x6"),
                         T(b, c, 100, h="0x7", err=1),                       # failed: excluded
                         T(a, b, 50, h="0x8", tx_type="TOKEN", asset="0xt")])   # token: excluded


def test_mcr_unique_flow_not_inflated_by_cycles():
    mc = MoneyCoverage(net(), [A[0]], stolen_eth=15.0)
    r = mc.evaluate({A[1], A[2], A[3]})
    assert r["A_raw_eth"] == pytest.approx(40.0)        # a<->b cycle counted 4 times by the old numerator
    assert r["A_unique_eth"] == pytest.approx(15.0)     # but only 15 ETH ever left the seed
    assert r["A_seed_eth"] == pytest.approx(15.0) and r["mcr"] == pytest.approx(1.0)
    assert 0.0 <= r["mcr_seed_scope"] <= 1.0
    legacy = money_coverage_ratio(net(), {A[1], A[2], A[3]}, {A[1]}, "code")
    assert legacy["uncapped"] > 1                         # the old accounting exceeded 1 on the same data


def test_mcr_unavailable_without_stolen_amount_and_bounded():
    mc = MoneyCoverage(net(), [A[0]])
    r = mc.evaluate({A[3]})
    assert r["mcr"] is None and r["A_stolen_eth"] is None
    assert r["mcr_seed_scope"] == pytest.approx(r["A_unique_eth"] / 15.0)
    big = MoneyCoverage(net(), [A[0]], stolen_eth=1.0).evaluate({A[1], A[3]})
    assert big["mcr"] == pytest.approx(1.0)               # min(A_unique, A_seed, A_stolen)/A_stolen


def test_expansion_rate_uses_reference_b_only():
    r = expansion_rate({"a", "b", "c", "d"}, {"a", "b"}, reference_a={"c"})
    assert r["additional"] == 2 and r["additional_in_reference_A"] == 1
    assert r["additional_verified"] is None and r["expansion_rate_verified"] is None   # no Reference B -> unavailable
    r = expansion_rate({"a", "b", "c", "d"}, {"a", "b"}, reference_a={"c"}, reference_b={"d"})
    assert r["additional_verified"] == 1 and r["expansion_rate_verified"] == pytest.approx(0.5)
    assert expansion_rate({"a"}, set(), reference_b=set())["expansion_rate_verified"] is None
