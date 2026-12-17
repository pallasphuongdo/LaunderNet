"""End-to-end tests.

* test_full_pipeline_synthetic: every CLI stage on the mocked Etherscan API
  (synthetic data — checks that outputs exist AND are internally consistent).
* test_live_etherscan_small: real free-API call on one small address range;
  runs only when ETHERSCAN_API_KEY is set (pytest -m integration).
"""
import json
import os

import httpx
import pandas as pd
import pytest

from laundernet import cli, pipeline
from laundernet.utils.config import REQUIRED_CASES
from synthetic_world import setup_demo_root


def test_full_pipeline_synthetic(tmp_path, project_root):
    world, mock = setup_demo_root(tmp_path, project_root, epochs=15)
    ctx = pipeline.Context.create(tmp_path)
    for c in ctx.cases:
        assert pipeline.fetch(ctx, c, transport=httpx.MockTransport(mock))["final_status"] == "COMPLETE"
    r = ["--root", str(tmp_path)]
    assert cli.main(r + ["validate-data", "--all-cases"]) == 0
    for cmd in ("run-laundernet", "run-ettracker", "run-baselines", "compare", "report-rq1", "report"):
        assert cli.main(r + [cmd, "--all-cases"]) == 0, cmd
    res = tmp_path / "results" / "corrected" / "run_001"               # default run directory
    assert not (tmp_path / "results" / "evaluation").exists()           # nothing written to the legacy layout
    ev = pd.read_csv(res / "reports" / "rq1_all_cases.csv")
    assert set(ev["method"]) == {"ETTracker", "UMDG", "GraphX", "LaunderNet - SPD-GNN", "LaunderNet", "DenseFlow", "DenseFlow+"}
    assert len(ev["case"].unique()) == len(REQUIRED_CASES)
    assert (ev["tp"] <= ev["ground_truth_in_input_graph"]).all()        # Bug 4 invariant
    assert ev["mcr_seed_scope"].dropna().between(0, 1).all()            # Bug 3 invariant
    for case in ev["case"].unique():
        det = res / "detection" / "graphx" / case
        final = json.loads((det / "laundernet_final.json").read_text())
        stages = json.loads((det / "stage_sets.json").read_text())
        assert set(stages["graphx"]) <= set(stages["final"])           # check 12: GraphX output never replaced
        assert final["original_source_accounts"] == [world.seeds[case]]
        assert final["flow_constraint_violations"] == 0
        assert final["backward_search_max_hop_reached"] <= 1 and final["graphx_max_depth"] == 1
        hashes = set(pd.read_csv(tmp_path / "data" / "processed" / case / "transfers.csv.gz")["tx_hash"])
        assert set(final["transaction_level_evidence_hashes"]) <= hashes
        gx = json.loads((res / "graph" / case / "graphx_stats.json").read_text())
        assert gx["spd_gnn_feedback"] is True and gx["hops"]["max_expanded_hop"] <= 1
        dense = json.loads((det / "dense_subgraph.json").read_text())
        assert dense["diagnostics"]["range_violations"] == 0           # Bug 1 invariant (strict mode in demo)
        gxi = json.loads((res / "graph" / case / "graphx_initial_stats.json").read_text())
        assert gxi["fanout_filter"]["recipients_marked"] == len(world.fanout[case])   # Bug 2: airdrop marked
        assert (det / "address_provenance.csv").exists()
        for n in ("denseflow", "denseflowplus"):
            assert (res / "detection" / "baselines" / case / f"{n}_execution_log.json").exists()
    assert json.loads((res / "training" / "spd_gnn_evaluation.json").read_text())["all_reproduced"] is True
    assert (res / "training" / "split_manifest.json").exists()
    assert (tmp_path / "reports" / "rq1_experimental_evaluation.md").exists()
    assert (res / "figures" / "13_performance_f1.png").exists()


@pytest.mark.integration
@pytest.mark.skipif(not os.environ.get("ETHERSCAN_API_KEY"), reason="needs ETHERSCAN_API_KEY")
def test_live_etherscan_small():
    import asyncio

    from laundernet.data.etherscan_client import EtherscanClient
    from laundernet.data.pagination import fetch_full_history

    seed = "0x09923e35f19687a524bbca7d42b92b6748534f25"   # NexusMutualHacker seed

    async def go():
        async with EtherscanClient(os.environ["ETHERSCAN_API_KEY"], requests_per_second=2.0) as c:
            b0 = await c.block_by_time(1607985774, "before")
            recs, log = await fetch_full_history(c, "txlist", seed, b0, b0 + 50_000)
            return b0, recs, log
    b0, recs, log = asyncio.run(go())
    assert b0 > 11_000_000 and log.complete
    assert all(int(r["blockNumber"]) >= b0 for r in recs)
