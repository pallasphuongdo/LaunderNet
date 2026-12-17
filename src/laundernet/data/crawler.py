"""Seven-case Etherscan crawler (shared by ETTracker and LaunderNet).

Crawl plan (breadth-first, depth <= crawl.max_depth)
----------------------------------------------------
depth 0  seeds: FULL history (txlist, txlistinternal, tokentx) from start_block,
         with block-range cursoring (complete pagination is verified).
depth>=1 recipients: PROBE (cap+1 records per type, all-time).  <= cap records
         means the probe is the complete history; > cap marks a high-activity
         address that no tracker will follow (probe-only by policy).
hashes   every qualifying OUTGOING transfer of a crawled, non-saturated address is
         enriched with `txlistinternal&txhash=` and its receipt (ERC-20 logs) so
         that all transfers sharing the hash can be aggregated.
frontier leaf/middle recipients of those hash groups that are not labeled SPs.
         This is the union of what UMDG and GraphX can follow, so one crawl serves
         both frameworks (no framework crawls separately).

The crawler never builds tracking graphs; it only acquires and stores data.
"""
from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any

from ..graph.graph_utils import SPLabels, TransferPolicy, recipient_patterns
from ..utils.config import Paths, is_address
from ..utils.logging import get_logger
from ..utils.progress import ProgressReporter
from ..utils.timing import read_json, write_json
from .checkpoint import CrawlCheckpoint
from .etherscan_client import DailyBudgetExceeded, EtherscanClient, EtherscanError, FatalAPIError
from .normalizer import norm_eoa, norm_internal, norm_receipt_logs, norm_token, read_raw, write_raw
from .pagination import fetch_full_history, fetch_probe

log = get_logger("crawler")

ACTIONS = ("txlist", "txlistinternal", "tokentx")
SEL_DECIMALS = "0x313ce567"   # decimals()
SEL_SYMBOL = "0x95d89b41"     # symbol()


def _decode_symbol(hexdata: str) -> str:
    try:
        b = bytes.fromhex(hexdata[2:])
        if len(b) >= 96:  # dynamic string
            ln = int.from_bytes(b[32:64], "big")
            return b[64:64 + ln].decode("utf-8", "ignore").strip("\x00")
        return b.rstrip(b"\x00").decode("utf-8", "ignore")  # bytes32 symbol
    except Exception:
        return ""


class CaseCrawler:
    def __init__(self, case: dict[str, Any], crawl_cfg: dict[str, Any], client: EtherscanClient,
                 paths: Paths, policy: TransferPolicy, sp_labels: SPLabels | None = None,
                 resume: bool = True):
        self.case = case
        self.name = case["name"]
        self.cfg = crawl_cfg.get("crawl", crawl_cfg)
        self.window = int(crawl_cfg.get("etherscan", {}).get("window_size", 10000))
        self.client = client
        self.paths = paths
        self.policy = policy
        self.sp = sp_labels or SPLabels()
        self.raw_dir = Paths.ensure(paths.raw_case(self.name))
        self.ckpt_path = self.raw_dir / "checkpoint.json"
        self.ckpt = CrawlCheckpoint.load(self.ckpt_path, self.name) if resume else CrawlCheckpoint(case=self.name)
        self.ckpt.max_depth = int(self.cfg.get("max_depth", 2))
        self.cap = int(self.cfg.get("probe_cap", 2000))
        self.max_queue = int(self.cfg.get("max_queue_addresses", 100000))
        self.token_meta: dict[str, dict[str, Any]] = read_json(self.raw_dir / "token_meta.json", {}) or {}
        self.is_contract: dict[str, bool] = read_json(self.raw_dir / "is_contract.json", {}) or {}
        self.progress: ProgressReporter | None = None
        self._requests_this_session = 0
        # EOA rows seen in any fetched address list, by hash (receipts carry no ETH value)
        self._eoa_rows: dict[str, dict] = {}

    # ------------------------------------------------------------------ public
    async def run(self) -> dict[str, Any]:
        t0 = time.perf_counter()
        self.ckpt.start_session()
        self.client.on_request = self._on_request
        status_note = ""
        fatal = False
        try:
            await self._resolve_blocks()
            if not self.ckpt.visited and not self.ckpt.frontier:
                self.ckpt.frontier = {s: 0 for s in self.case["seeds"]}
                self.ckpt.queue_total = len(self.ckpt.frontier)
            self._clear_satisfied_failures()
            self._restore_failed_work()
            for depth in range(0, self.ckpt.max_depth + 1):
                await self._crawl_depth(depth)
                self.ckpt.depth_completed = max(self.ckpt.depth_completed, depth)
                self.ckpt.save(self.ckpt_path)
        except DailyBudgetExceeded as exc:
            status_note = f"stopped: {exc}. Re-run with --resume after the daily quota resets."
        except FatalAPIError as exc:
            status_note = f"fatal API error: {exc}"
            fatal = True
        finally:
            elapsed = time.perf_counter() - t0
            self.ckpt.status_note = status_note
            self.ckpt.end_session(elapsed, self._requests_this_session)
            self.ckpt.save(self.ckpt_path)
            write_json(self.raw_dir / "token_meta.json", self.token_meta)
            write_json(self.raw_dir / "is_contract.json", self.is_contract)
        from .validator import build_crawl_report  # local import avoids a cycle

        report = build_crawl_report(self.name, self.paths, client_stats=self.client.stats.to_dict(),
                                    progress=self.progress.snapshot() if self.progress else None,
                                    fatal=fatal)
        log.info("[%s] crawl finished: status=%s", self.name, report["final_status"])
        return report

    def _clear_satisfied_failures(self) -> None:
        for task in list(self.ckpt.failed):
            kind, _, key = task.partition(":")
            resolved = (
                (kind == "address" and (self.raw_dir / "address" / f"{key}.json.gz").exists())
                or (kind == "hash" and (self.raw_dir / "hash" / f"{key}.json.gz").exists())
                or (kind == "code" and key in self.is_contract)
                or (kind == "token" and key in self.token_meta)
            )
            if resolved:
                self.ckpt.failed.pop(task, None)

    def _restore_failed_work(self) -> None:
        failed_kinds = {task.partition(":")[0] for task in self.ckpt.failed}
        retry_addresses: dict[str, int] = {}
        for task in self.ckpt.failed:
            kind, _, address = task.partition(":")
            if kind == "address":
                retry_addresses[address] = int(self.ckpt.visited.get(address, {}).get("depth", 0))
        if failed_kinds & {"hash", "code", "token"}:
            for address, info in self.ckpt.visited.items():
                if info.get("ok"):
                    retry_addresses.setdefault(address, int(info.get("depth", 0)))
        self.ckpt.frontier.update(retry_addresses)
        if retry_addresses:
            log.info("[%s] retrying unresolved requests using %d saved address histories",
                     self.name, len(retry_addresses))

    # ------------------------------------------------------------------ steps
    def _on_request(self, params: dict, from_cache: bool) -> None:
        if self.progress is None:
            return
        if from_cache:
            self.progress.total = max(self.progress.completed, self.progress.total - 1)
        else:
            self._requests_this_session += 1
            self.progress.update(1)
            if self._requests_this_session % int(self.cfg.get("checkpoint_every_requests", 25)) == 0:
                self.ckpt.save(self.ckpt_path)

    async def _resolve_blocks(self) -> None:
        if self.ckpt.start_block is None:
            self.ckpt.start_block = await self.client.block_by_time(int(self.case["start_timestamp"]), "before")
        if self.ckpt.end_block is None:
            self.ckpt.end_block = int(self.case.get("end_block") or await self.client.latest_block())
        self.ckpt.save(self.ckpt_path)
        log.info("[%s] block range %s..%s", self.name, self.ckpt.start_block, self.ckpt.end_block)

    def _new_progress(self, title: str, total: int) -> ProgressReporter:
        self.progress = ProgressReporter(f"[{self.name}] {title}", total, unit="requests",
                                         window=int(self.cfg.get("eta_window", 50)),
                                         interval=float(self.cfg.get("progress_interval_seconds", 2.0)))
        return self.progress

    async def _crawl_depth(self, depth: int) -> None:
        # Every pending address of this depth, INCLUDING ones already fetched before an
        # interruption: they are re-loaded from their raw files (no API call) so that the
        # hash-enrichment and frontier steps of this depth are replayed completely.
        todo = sorted(a for a, d in self.ckpt.frontier.items() if d == depth)
        if not todo:
            return
        mode = "full" if depth == 0 else "probe"
        self._new_progress(f"Crawling address histories (depth {depth}, {mode})", 3 * len(todo))
        results = await asyncio.gather(*(self._fetch_address(a, depth, mode) for a in todo))
        self.progress.update(0, force=True)

        # ----- hash enrichment for qualifying outgoing transfers
        hashes: dict[str, int] = {}
        out_rows: dict[str, list[dict]] = {}
        for addr, obj in zip(todo, results):
            if obj is None or obj.get("saturated"):
                continue
            rows = self._rows_from_address(obj)
            mine = [r for r in rows if r["from"] == addr and r["block_number"] >= self.ckpt.start_block
                    and self.policy.qualifies(r)]
            out_rows[addr] = mine
            for r in mine:
                hashes.setdefault(r["tx_hash"], r["timestamp"])
        if self.cfg.get("enrich_hashes", True) and hashes:
            pending = sorted(h for h in hashes if not (self.raw_dir / "hash" / f"{h}.json.gz").exists())
            self._new_progress(f"Enriching transaction hashes (depth {depth})", 2 * len(pending))
            await asyncio.gather(*(self._fetch_hash(h, hashes[h]) for h in pending))
            self.progress.update(0, force=True)
        groups = {h: self._group_rows(h) for h in hashes}
        await self._resolve_token_meta(groups)
        groups = {h: self._group_rows(h) for h in hashes}  # re-scale with decimals now known

        # ----- next frontier
        new_candidates: set[str] = set()
        for addr, mine in out_rows.items():
            for h in {r["tx_hash"] for r in mine}:
                pats = recipient_patterns(groups.get(h, []), addr, exclude=self.case["seeds"])
                for cand in pats["leaf"] | pats["middle"]:
                    if not is_address(cand):
                        continue
                    if self.sp.is_sp(cand):
                        self.ckpt.skipped_sp += 1
                        continue
                    new_candidates.add(cand)
        if self.cfg.get("resolve_is_contract", True):
            need = sorted(c for c in new_candidates | set(todo) if c not in self.is_contract)
            if need:
                self._new_progress(f"Resolving contract flags (depth {depth})", len(need))
                await asyncio.gather(*(self._fetch_code(a) for a in need))
                self.progress.update(0, force=True)
        if depth < self.ckpt.max_depth:
            for cand in sorted(new_candidates):
                if cand in self.ckpt.frontier or cand in self.ckpt.visited:
                    continue
                if self.ckpt.queue_total >= self.max_queue:
                    self.ckpt.queue_limit_hit = True
                    break
                self.ckpt.frontier[cand] = depth + 1
                self.ckpt.queue_total += 1
        for a in todo:
            self.ckpt.frontier.pop(a, None)

    # ------------------------------------------------------------------ fetchers
    async def _fetch_address(self, address: str, depth: int, mode: str) -> dict | None:
        path = self.raw_dir / "address" / f"{address}.json.gz"
        if path.exists():
            obj = read_raw(path)
            self.ckpt.visited[address] = {"depth": depth, "mode": obj.get("mode"), "ok": True,
                                          "saturated": obj.get("saturated", False)}
            if self.progress:
                self.progress.total = max(self.progress.completed, self.progress.total - 3)
            return obj
        actions: dict[str, Any] = {}
        try:
            for action in ACTIONS:
                if mode == "full":
                    recs, plog = await fetch_full_history(self.client, action, address, self.ckpt.start_block,
                                                          self.ckpt.end_block, self.window)
                    if len(plog.queries) > 1 and self.progress:
                        self.progress.add_total(len(plog.queries) - 1)
                else:
                    recs, plog = await fetch_probe(self.client, action, address, self.cap, self.ckpt.end_block)
                actions[action] = {"records": recs, "log": plog.to_dict()}
                if self.progress:
                    self.progress.update(0, items=len(recs))
        except FatalAPIError:
            raise
        except DailyBudgetExceeded:
            raise
        except EtherscanError as exc:
            self.ckpt.failed[f"address:{address}"] = str(exc)
            self.ckpt.visited[address] = {"depth": depth, "mode": mode, "ok": False}
            return None
        saturated = any(a["log"]["saturated"] for a in actions.values())
        if saturated:
            self.ckpt.skipped_saturated += 1
        obj = {"address": address, "depth": depth, "mode": mode, "saturated": saturated,
               "start_block": self.ckpt.start_block, "end_block": self.ckpt.end_block,
               "fetched_at": int(time.time()), "actions": actions}
        write_raw(path, obj)
        self.ckpt.failed.pop(f"address:{address}", None)
        self.ckpt.visited[address] = {"depth": depth, "mode": mode, "ok": True, "saturated": saturated}
        return obj

    async def _fetch_hash(self, txhash: str, timestamp: int) -> None:
        path = self.raw_dir / "hash" / f"{txhash}.json.gz"
        try:
            internal = await self.client.account_list("txlistinternal", txhash=txhash)
            if self.progress:
                self.progress.update(0, items=len(internal))
            receipt = await self.client.receipt(txhash)
        except (FatalAPIError, DailyBudgetExceeded):
            raise
        except EtherscanError as exc:
            self.ckpt.failed[f"hash:{txhash}"] = str(exc)
            return
        write_raw(path, {"hash": txhash, "timestamp": timestamp, "internal": internal, "receipt": receipt})
        self.ckpt.failed.pop(f"hash:{txhash}", None)

    async def _fetch_code(self, address: str) -> None:
        try:
            code = await self.client.get_code(address)
            self.is_contract[address] = bool(code and code not in ("0x", "0x0"))
            self.ckpt.failed.pop(f"code:{address}", None)
        except (FatalAPIError, DailyBudgetExceeded):
            raise
        except EtherscanError as exc:
            self.ckpt.failed[f"code:{address}"] = str(exc)

    async def _resolve_token_meta(self, groups: dict[str, list[dict]]) -> None:
        need = sorted({r["asset"] for g in groups.values() for r in g
                       if r["tx_type"] == "TOKEN" and r["asset"] not in self.token_meta and r["token_decimals"] < 0})
        if not need:
            return
        self._new_progress("Resolving token decimals/symbols", 2 * len(need))

        async def one(contract: str) -> None:
            try:
                dec = await self.client.eth_call(contract, SEL_DECIMALS)
                sym = await self.client.eth_call(contract, SEL_SYMBOL)
                d = int(dec, 16) if isinstance(dec, str) and dec not in ("0x", "") else None
                self.token_meta[contract] = {"decimals": d if d is not None and d <= 77 else None,
                                             "symbol": _decode_symbol(sym) if isinstance(sym, str) else ""}
                self.ckpt.failed.pop(f"token:{contract}", None)
            except (FatalAPIError, DailyBudgetExceeded):
                raise
            except EtherscanError as exc:
                self.ckpt.failed[f"token:{contract}"] = str(exc)

        await asyncio.gather(*(one(c) for c in need))
        self.progress.update(0, force=True)

    # ------------------------------------------------------------------ helpers
    def _rows_from_address(self, obj: dict) -> list[dict]:
        acts = obj.get("actions", {})
        rows = [norm_eoa(r) for r in acts.get("txlist", {}).get("records", [])]
        for r in rows:
            self._eoa_rows[r["tx_hash"]] = r
        rows += [norm_internal(r) for r in acts.get("txlistinternal", {}).get("records", [])]
        for r in acts.get("tokentx", {}).get("records", []):
            n = norm_token(r)
            if n["token_decimals"] >= 0:
                self.token_meta.setdefault(n["asset"], {"decimals": n["token_decimals"], "symbol": n["token_symbol"]})
            rows.append(n)
        return rows

    def _group_rows(self, txhash: str) -> list[dict]:
        """All transfers of a hash: EOA tx + internal-by-hash + receipt token logs."""
        path = self.raw_dir / "hash" / f"{txhash}.json.gz"
        rows: list[dict] = []
        if not path.exists():
            return rows
        obj = read_raw(path)
        receipt = obj.get("receipt") or {}
        ts = int(obj.get("timestamp") or 0)
        if txhash in self._eoa_rows:
            rows.append(self._eoa_rows[txhash])
        elif receipt:
            # EOA value unknown from the receipt alone: keep the edge with value 0 (structure only)
            rows.append({"tx_hash": txhash, "tx_type": "EOA", "from": (receipt.get("from") or "").lower(),
                         "to": (receipt.get("to") or receipt.get("contractAddress") or "").lower(),
                         "value_raw": "0", "value": 0.0, "asset": "ETH",
                         "is_error": int(receipt.get("status") in ("0x0", "0")),
                         "block_number": int(receipt.get("blockNumber", "0x0"), 16), "timestamp": ts,
                         "token_decimals": 18})
        rows += [norm_internal(r, "txlistinternal_hash", txhash) for r in obj.get("internal") or []]
        rows += norm_receipt_logs(receipt, ts, self.token_meta)
        return rows


async def crawl_case(case: dict[str, Any], crawl_cfg: dict[str, Any], paths: Paths, policy: TransferPolicy,
                     sp_labels: SPLabels | None, api_key: str | None, resume: bool = True,
                     transport=None) -> dict[str, Any]:
    async with EtherscanClient.from_config(crawl_cfg, api_key, cache_dir=paths.cache / "etherscan",
                                           transport=transport) as client:
        crawler = CaseCrawler(case, crawl_cfg, client, paths, policy, sp_labels, resume=resume)
        return await crawler.run()
