"""Crawl completeness validation -> data/raw/{case}/crawl_report.json.

The report is computed from the raw files on disk plus the checkpoint, so it can
be regenerated independently of the crawl (`validate-data`).

Status rules
------------
FAILED      a fatal API error occurred (invalid key, PRO-only endpoint), the block
            range was never resolved, or no seed history exists.
INCOMPLETE  any of: failed/unresolved requests; missing raw files for visited
            addresses; a required transaction type missing for an address;
            unverified pagination (full mode not complete, unsplittable block);
            hash enrichment missing for a qualifying outgoing hash; frontier not
            exhausted (depth not finished, budget stop); invalid addresses or
            records without hash / block / timestamp.
COMPLETE    none of the above.  Scope: every address in the crawl plan has a
            verified complete history (seeds: full range; others: all-time
            probe returned < cap+1).  High-activity addresses (probe saturated)
            are listed in `probe_only_high_activity`; by design they are never
            tracked by either framework and their histories are not required.
"""
from __future__ import annotations

import time
from collections import Counter
from pathlib import Path
from typing import Any

from ..utils.config import Paths, is_address
from ..utils.timing import read_json, write_json
from .checkpoint import CrawlCheckpoint
from .normalizer import read_raw

REQUIRED_ACTIONS = ("txlist", "txlistinternal", "tokentx")


def _check_records(records: list[dict], counters: Counter, kind: str) -> None:
    seen: set[tuple] = set()
    for r in records:
        h = (r.get("hash") or "").lower()
        if not h or not h.startswith("0x") or len(h) != 66:
            counters["missing_transaction_hashes"] += 1
        if not str(r.get("blockNumber", "")).strip():
            counters["missing_block_numbers"] += 1
        if not str(r.get("timeStamp", "")).strip():
            counters["missing_timestamps"] += 1
        for fld in ("from", "to"):
            v = (r.get(fld) or "").lower()
            if v and not is_address(v):
                counters["invalid_addresses"] += 1
        key = (h, r.get("traceId"), r.get("logIndex"), r.get("from"), r.get("to"), r.get("value"),
               r.get("contractAddress"))
        if key in seen:
            counters[f"duplicate_records_{kind}"] += 1
        seen.add(key)


def build_crawl_report(case: str, paths: Paths, client_stats: dict[str, Any] | None = None,
                       progress: dict[str, Any] | None = None, fatal: bool = False) -> dict[str, Any]:
    raw_dir = paths.raw_case(case)
    ckpt = CrawlCheckpoint.load(raw_dir / "checkpoint.json", case)
    counters: Counter = Counter()
    problems: list[str] = []
    n_ext = n_int = n_tok = 0
    hashes: set[str] = set()
    pagination_ok = True
    probe_only: list[str] = []
    incomplete_ranges: list[dict[str, Any]] = []
    addr_dir = raw_dir / "address"
    visited = ckpt.visited

    for addr, info in sorted(visited.items()):
        path = addr_dir / f"{addr}.json.gz"
        if not info.get("ok"):
            problems.append(f"address {addr}: fetch failed")
            continue
        if not path.exists():
            problems.append(f"address {addr}: raw file missing")
            counters["missing_raw_files"] += 1
            continue
        obj = read_raw(path)
        acts = obj.get("actions", {})
        for action in REQUIRED_ACTIONS:
            if action not in acts:
                problems.append(f"address {addr}: {action} not retrieved")
                counters["missing_transaction_types"] += 1
                pagination_ok = False
                continue
            plog = acts[action].get("log", {})
            recs = acts[action].get("records", [])
            _check_records(recs, counters, action)
            for r in recs:
                if r.get("hash"):
                    hashes.add(r["hash"].lower())
            if action == "txlist":
                n_ext += len(recs)
            elif action == "txlistinternal":
                n_int += len(recs)
            else:
                n_tok += len(recs)
            if plog.get("mode") == "full" and not plog.get("complete"):
                pagination_ok = False
                incomplete_ranges.append({"address": addr, "action": action,
                                          "unsplittable_blocks": plog.get("unsplittable_blocks", [])})
        if obj.get("saturated"):
            probe_only.append(addr)

    hash_dir = raw_dir / "hash"
    n_hash_files = 0
    n_int_by_hash = n_receipt_logs = 0
    if hash_dir.exists():
        for f in hash_dir.glob("*.json.gz"):
            obj = read_raw(f)
            n_hash_files += 1
            n_int_by_hash += len(obj.get("internal") or [])
            n_receipt_logs += len((obj.get("receipt") or {}).get("logs") or [])
            hashes.add(obj["hash"])
            if obj.get("receipt") is None:
                counters["hash_without_receipt"] += 1

    failed = dict(ckpt.failed)
    failed_hash = [k for k in failed if k.startswith("hash:")]
    failed_addr = [k for k in failed if k.startswith("address:")]
    frontier_left = len(ckpt.frontier)
    if ckpt.start_block is None:
        problems.append("start block was never resolved")
    if failed:
        problems.append(f"{len(failed)} unresolved request groups ({len(failed_addr)} address, {len(failed_hash)} hash)")
    if frontier_left:
        problems.append(f"{frontier_left} addresses still waiting in the crawl frontier")
    if ckpt.depth_completed < ckpt.max_depth:
        problems.append(f"crawl depth {ckpt.depth_completed} < configured max_depth {ckpt.max_depth}")
    if not pagination_ok:
        problems.append("pagination not verified for at least one full-history query")
    for k in ("missing_transaction_hashes", "missing_block_numbers", "missing_timestamps", "invalid_addresses",
              "hash_without_receipt"):
        if counters.get(k):
            problems.append(f"{counters[k]} {k.replace('_', ' ')}")

    seeds_ok = any(v.get("ok") and v.get("depth") == 0 for v in visited.values())
    if fatal or ckpt.start_block is None or not seeds_ok:
        status = "FAILED"
    elif problems:
        status = "INCOMPLETE"
    else:
        status = "COMPLETE"

    dup_total = sum(v for k, v in counters.items() if k.startswith("duplicate_records_"))
    stats = client_stats or {}
    prog = progress or {}
    report = {
        "case": case,
        "generated_at": int(time.time()),
        "block_range": {"start_block": ckpt.start_block, "end_block": ckpt.end_block},
        "max_depth": ckpt.max_depth,
        "depth_completed": ckpt.depth_completed,
        "addresses_crawled": sum(1 for v in visited.values() if v.get("ok")),
        "addresses_by_mode": dict(Counter(v.get("mode") for v in visited.values() if v.get("ok"))),
        "external_transactions": n_ext,
        "internal_transactions": n_int,
        "token_transfers": n_tok,
        "hash_enrichments": n_hash_files,
        "internal_transfers_by_hash": n_int_by_hash,
        "receipt_logs": n_receipt_logs,
        "unique_transaction_hashes": len(hashes),
        "duplicate_records": dup_total,
        "duplicate_records_by_type": {k.replace("duplicate_records_", ""): v for k, v in counters.items()
                                      if k.startswith("duplicate_records_")},
        "failed_requests": int(stats.get("failed_requests", 0)),
        "retried_requests": int(stats.get("retried_requests", 0)),
        "requests_sent_this_session": int(stats.get("requests_sent", 0)),
        "cache_hits_this_session": int(stats.get("cache_hits", 0)),
        "unresolved_request_groups": failed,
        "missing_records_identified": int(sum(counters.get(k, 0) for k in (
            "missing_transaction_hashes", "missing_block_numbers", "missing_timestamps", "missing_raw_files",
            "missing_transaction_types", "hash_without_receipt"))),
        "record_checks": {k: v for k, v in counters.items() if not k.startswith("duplicate_records_")},
        "pagination_complete": pagination_ok,
        "incomplete_ranges": incomplete_ranges,
        "probe_only_high_activity": probe_only,
        "skipped_labeled_sp_recipients": ckpt.skipped_sp,
        "queue_limit_hit": ckpt.queue_limit_hit,
        "frontier_remaining": frontier_left,
        "crawl_duration_seconds": round(ckpt.elapsed_seconds, 1),
        "estimated_remaining_seconds": prog.get("eta_seconds") if status != "COMPLETE" else 0,
        "sessions": ckpt.sessions,
        "problems": problems,
        "final_status": status,
        "status_note": ckpt.status_note,
        "completeness_scope": (
            "Seeds: full history from start_block verified by block-range pagination. Other crawled addresses: "
            "all-time probe of cap+1 records per type; < cap+1 records => verified complete. "
            "Addresses in probe_only_high_activity are excluded from tracking by design."),
    }
    write_json(raw_dir / "crawl_report.json", report)
    write_json(paths.result_dir("crawling") / f"{case}_crawl_report.json", report)
    return report
