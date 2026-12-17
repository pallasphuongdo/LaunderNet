"""Algorithm 3: max-flow value, capacity & conservation, provenance, multi-seed."""
import pandas as pd
import pytest

from conftest import T
from laundernet.detection.max_flow import FlowTracer, trace_laundering_paths


def net():
    return pd.DataFrame([
        T("s", "a", 10, h="0x1"), T("s", "b", 5, h="0x2"), T("a", "b", 4, h="0x3"),
        T("a", "t", 3, h="0x4"), T("b", "t", 8, h="0x5"), T("b", "t", 1, h="0x6"),   # parallel transfers
        T("x", "t", 100, h="0x7"),                                                   # not reachable from s
        T("s", "a", 1, h="0x8", tx_type="TOKEN", asset="0xtok"),                     # tokens carry no capacity
    ])


@pytest.mark.parametrize("solver", ["ortools", "networkx"])
def test_flow_value_and_constraints(solver):
    tr = FlowTracer(net(), ["s"], unit=1e-9, solver=solver)
    res = tr.trace(["t"])
    pt = res["per_target"][0]
    assert pt["max_flow_eth"] == pytest.approx(12.0)                  # cut {a->t 3, b->t 9}
    assert pt["capacity_constraint"] and pt["flow_conservation"] and res["constraint_violations"] == 0
    assert "x" not in res["F"] and {"s", "a", "b", "t"} <= set(res["F"])


def test_paths_carry_transaction_provenance():
    res = trace_laundering_paths(net(), ["t", "b"], ["s"], {"max_flow": {"capacity_unit_eth": 1e-9}})
    assert set(res["M"]) == {"s", "a", "b", "t"}
    hashes = {h["tx_hash"] for p in res["paths"] for h in p["hops"]}
    assert hashes <= {"0x1", "0x2", "0x3", "0x4", "0x5", "0x6"} and "0x7" not in hashes
    to_t = [p for p in res["paths"] if p["target"] == "t"]
    assert sum(p["flow_eth"] for p in to_t) == pytest.approx(12.0)
    # joint flow to {t, b}: s->b 5 + (a forwards at most 4 + 3 of its 10) = 12; shared capacity counted once
    assert res["estimated_illicit_flow_eth"] == pytest.approx(12.0)


def test_multiple_seeds_use_super_source():
    df = pd.concat([net(), pd.DataFrame([T("s2", "t", 2, h="0x9")])])
    res = trace_laundering_paths(df, ["t"], ["s", "s2"], {})
    assert res["per_target"][0]["max_flow_eth"] == pytest.approx(14.0)
    assert "__super_source__" not in res["M"]
