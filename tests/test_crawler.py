"""Etherscan client, pagination, retry, checkpoint/resume and completeness validation (mocked API)."""
import asyncio
import json

import httpx
import pytest

from laundernet.data.etherscan_client import (EtherscanClient, FatalAPIError, RetryableError, WindowTooLargeError,
                                              validate_payload)
from laundernet.data.checkpoint import CrawlCheckpoint
from laundernet.data.crawler import CaseCrawler
from laundernet.data.pagination import fetch_full_history, fetch_probe
from laundernet.graph.graph_utils import SPLabels, TransferPolicy
from laundernet.pipeline import Context, fetch
from laundernet.utils.config import Paths
from synthetic_world import setup_demo_root


def test_validate_payload_variants():
    assert validate_payload({"module": "account"}, {"status": "1", "message": "OK", "result": [1]}) == [1]
    assert validate_payload({"module": "account"}, {"status": "0", "message": "No transactions found", "result": []}) == []
    with pytest.raises(RetryableError):
        validate_payload({"module": "account"}, {"status": "0", "message": "NOTOK", "result": "Max rate limit reached"})
    with pytest.raises(FatalAPIError):
        validate_payload({"module": "account"}, {"status": "0", "message": "NOTOK", "result": "Invalid API Key"})
    with pytest.raises(WindowTooLargeError):
        validate_payload({"module": "account"}, {"status": "0", "message": "NOTOK",
                                                 "result": "Result window is too large, PageNo x Offset size must be less than or equal to 10000"})
    assert validate_payload({"module": "proxy"}, {"jsonrpc": "2.0", "id": 1, "result": "0x10"}) == "0x10"


def _pager_transport(n_records: int, per_block: int = 3, fail_first: int = 0):
    """Address with n_records txs, `per_block` per block; first `fail_first` calls are rate-limited."""
    recs = [{"hash": f"0x{i:064x}", "blockNumber": str(100 + i // per_block), "timeStamp": str(1000 + i),
             "from": "0x" + "a" * 40, "to": "0x" + "b" * 40, "value": "1"} for i in range(n_records)]
    state = {"calls": 0}

    def handler(request):
        state["calls"] += 1
        if state["calls"] <= fail_first:
            return httpx.Response(200, json={"status": "0", "message": "NOTOK", "result": "Max rate limit reached"})
        q = dict(request.url.params)
        sb, eb, off = int(q["startblock"]), int(q["endblock"]), int(q["offset"])
        sel = [r for r in recs if sb <= int(r["blockNumber"]) <= eb][:off]
        if not sel:
            return httpx.Response(200, json={"status": "0", "message": "No transactions found", "result": []})
        return httpx.Response(200, json={"status": "1", "message": "OK", "result": sel})
    return httpx.MockTransport(handler), recs, state


def _client(transport, **kw):
    return EtherscanClient("k", requests_per_second=1000, max_retries=4, backoff_base_seconds=0.001,
                           backoff_max_seconds=0.002, transport=transport, **kw)


def test_block_cursor_pagination_is_complete_and_duplicate_free():
    transport, recs, _ = _pager_transport(25, per_block=3)

    async def go():
        async with _client(transport) as c:
            return await fetch_full_history(c, "txlist", "0x" + "a" * 40, 0, 10**9, window=10)
    out, log = asyncio.run(go())
    assert log.complete
    assert len(log.queries) > 2                      # had to split the window several times
    assert sorted(r["hash"] for r in out) == sorted(r["hash"] for r in recs)
    assert len({r["hash"] for r in out}) == len(out)


def test_unsplittable_block_is_reported_incomplete():
    transport, _, _ = _pager_transport(30, per_block=30)   # 30 records in ONE block, window 10

    async def go():
        async with _client(transport) as c:
            return await fetch_full_history(c, "txlist", "0x" + "a" * 40, 0, 10**9, window=10)
    _, log = asyncio.run(go())
    assert not log.complete and log.unsplittable_blocks == [100]   # the single 30-record block


def test_probe_saturation_and_retry_counting():
    transport, _, state = _pager_transport(12, fail_first=2)

    async def go():
        async with _client(transport) as c:
            res = await fetch_probe(c, "txlist", "0x" + "a" * 40, cap=5, end_block=10**9)
            return res, c.stats
    (recs, log), stats = asyncio.run(go())
    assert log.saturated and not log.complete and len(recs) == 6
    assert stats.retried_requests == 1 and stats.retry_attempts == 2


def test_cache_prevents_repeat_requests(tmp_path):
    transport, _, state = _pager_transport(4)

    async def go():
        async with _client(transport, cache_dir=tmp_path) as c:
            await c.account_list("txlist", address="0x" + "a" * 40, startblock=0, endblock=10**9)
            await c.account_list("txlist", address="0x" + "a" * 40, startblock=0, endblock=10**9)
            return c.stats
    st = asyncio.run(go())
    assert state["calls"] == 1 and st.cache_hits == 1


def test_crawl_complete_resume_and_invalid_key(tmp_path, project_root):
    world, mock = setup_demo_root(tmp_path, project_root)
    ctx = Context.create(tmp_path)
    case = "NexusMutualHacker"
    rep = fetch(ctx, case, transport=httpx.MockTransport(mock))
    assert rep["final_status"] == "COMPLETE"
    assert rep["addresses_crawled"] >= 8 and rep["external_transactions"] > 0
    assert rep["internal_transactions"] > 0 and rep["token_transfers"] > 0
    assert rep["probe_only_high_activity"], "the high-activity address must be probe-only"
    assert rep["pagination_complete"] and rep["failed_requests"] == 0
    calls = mock.calls
    rep2 = fetch(Context.create(tmp_path), case, transport=httpx.MockTransport(mock))   # resume
    assert mock.calls - calls <= 1          # only the uncached latest-block lookup may hit the API
    assert rep2["final_status"] == "COMPLETE"
    # invalid key on a fresh case -> FAILED
    (tmp_path / ".env").write_text("ETHERSCAN_API_KEY=bad\n")
    import os
    os.environ.pop("ETHERSCAN_API_KEY", None)
    rep3 = fetch(Context.create(tmp_path), "VulcanForged", transport=httpx.MockTransport(mock))
    assert rep3["final_status"] == "FAILED"
    os.environ.pop("ETHERSCAN_API_KEY", None)


def test_interrupted_crawl_is_incomplete_then_resumes(tmp_path, project_root):
    world, mock = setup_demo_root(tmp_path, project_root)
    import os
    os.environ.pop("ETHERSCAN_API_KEY", None)
    budget_cfg = tmp_path / "configs" / "crawler.yaml"
    txt = budget_cfg.read_text().replace("daily_request_budget: 100000", "daily_request_budget: 20")
    budget_cfg.write_text(txt)
    rep = fetch(Context.create(tmp_path), "BitmartHack", transport=httpx.MockTransport(mock))
    assert rep["final_status"] == "INCOMPLETE" and "quota" in rep["status_note"]
    budget_cfg.write_text(txt.replace("daily_request_budget: 20", "daily_request_budget: 100000"))
    rep = fetch(Context.create(tmp_path), "BitmartHack", transport=httpx.MockTransport(mock))
    assert rep["final_status"] == "COMPLETE"
    os.environ.pop("ETHERSCAN_API_KEY", None)


def test_resume_retries_saved_enrichment_failures(tmp_path, project_root, monkeypatch):
    _, mock = setup_demo_root(tmp_path, project_root)
    monkeypatch.delenv("ETHERSCAN_API_KEY", raising=False)
    mock.rate_limit_every = 0

    crawler_cfg = tmp_path / "configs" / "crawler.yaml"
    crawler_cfg.write_text(crawler_cfg.read_text().replace("max_retries: 6", "max_retries: 0"))
    state = {"fail_code": True, "code_requests": 0}

    def flaky_transport(request):
        if dict(request.url.params).get("action") == "eth_getCode":
            state["code_requests"] += 1
            if state["fail_code"]:
                return httpx.Response(429)
        return mock(request)

    transport = httpx.MockTransport(flaky_transport)
    rep = fetch(Context.create(tmp_path), "NexusMutualHacker", transport=transport)
    assert rep["final_status"] == "INCOMPLETE"
    assert any(k.startswith("code:") for k in rep["unresolved_request_groups"])

    state["fail_code"] = False
    before_retry = state["code_requests"]
    rep = fetch(Context.create(tmp_path), "NexusMutualHacker", transport=transport)
    assert state["code_requests"] > before_retry
    assert rep["final_status"] == "COMPLETE"


def test_resume_clears_failure_when_token_metadata_is_already_saved(tmp_path):
    contract = "0x" + "a" * 40
    paths = Paths(tmp_path)
    raw_dir = paths.raw_case("case")
    raw_dir.mkdir(parents=True)
    (raw_dir / "token_meta.json").write_text(
        json.dumps({contract: {"decimals": 18, "symbol": "T"}})
    )
    checkpoint = CrawlCheckpoint(case="case", failed={f"token:{contract}": "old rate-limit error"})
    checkpoint.save(raw_dir / "checkpoint.json")

    crawler = CaseCrawler({"name": "case", "seeds": []}, {"crawl": {}}, None, paths, None)
    crawler._clear_satisfied_failures()

    assert crawler.ckpt.failed == {}
