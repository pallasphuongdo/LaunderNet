"""Normalization of raw Etherscan records into one shared transfer schema.

Every transfer, whatever its origin, becomes one row:

    record_id, tx_hash, block_number, timestamp, tx_type (EOA|INTERNAL|TOKEN),
    from, to, value_raw (exact integer string), value (float, ETH or token units),
    asset ("ETH" or token contract), token_symbol, token_decimals,
    is_error, gas, gas_price, gas_used, trace_id, log_index, source

Transaction-type information, hashes, timestamps and token metadata are never
dropped.  Both the ETTracker baseline and LaunderNet consume this table.

Deduplication rules
-------------------
EOA       key = tx_hash
INTERNAL  hashes enriched via `txlistinternal&txhash=` are authoritative for
          that hash; otherwise rows from address lists are merged by
          (hash, traceId) or, without traceId, as a multiset (max multiplicity
          per source list)
TOKEN     hashes enriched via the receipt are authoritative (one row per
          Transfer log, keyed by logIndex); otherwise address-list rows are
          merged as a multiset over (hash, contract, from, to, value_raw)
"""
from __future__ import annotations

import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

ZERO = "0x0000000000000000000000000000000000000000"
TRANSFER_TOPIC = "0xddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3ef"

COLUMNS = [
    "record_id", "tx_hash", "block_number", "timestamp", "tx_type", "from", "to",
    "value_raw", "value", "asset", "token_symbol", "token_decimals", "is_error",
    "gas", "gas_price", "gas_used", "trace_id", "log_index", "source",
]


def _lower(x: Any) -> str:
    return (x or "").strip().lower()


def _int(x: Any, default: int = 0) -> int:
    try:
        if isinstance(x, str) and x.startswith("0x"):
            return int(x, 16)
        return int(x)
    except (TypeError, ValueError):
        return default


def _scaled(raw: int, decimals: int) -> float:
    if decimals is None or decimals < 0:
        return float(raw)
    return raw / (10 ** decimals)


def norm_eoa(r: dict[str, Any]) -> dict[str, Any]:
    raw = _int(r.get("value"))
    to = _lower(r.get("to")) or _lower(r.get("contractAddress"))
    failed = str(r.get("isError", "0")) == "1" or str(r.get("txreceipt_status", "1")) == "0"
    return {
        "record_id": f"E:{_lower(r.get('hash'))}",
        "tx_hash": _lower(r.get("hash")), "block_number": _int(r.get("blockNumber")),
        "timestamp": _int(r.get("timeStamp")), "tx_type": "EOA",
        "from": _lower(r.get("from")), "to": to, "value_raw": str(raw), "value": raw / 1e18,
        "asset": "ETH", "token_symbol": "ETH", "token_decimals": 18, "is_error": int(failed),
        "gas": _int(r.get("gas")), "gas_price": _int(r.get("gasPrice")), "gas_used": _int(r.get("gasUsed")),
        "trace_id": "", "log_index": -1, "source": "txlist",
    }


def norm_internal(r: dict[str, Any], source: str = "txlistinternal", parent_hash: str | None = None) -> dict[str, Any]:
    raw = _int(r.get("value"))
    h = _lower(r.get("hash")) or _lower(parent_hash)
    trace = str(r.get("traceId", "") or "")
    to = _lower(r.get("to")) or _lower(r.get("contractAddress"))
    return {
        "record_id": f"I:{h}:{trace}" if trace else "",
        "tx_hash": h, "block_number": _int(r.get("blockNumber")), "timestamp": _int(r.get("timeStamp")),
        "tx_type": "INTERNAL", "from": _lower(r.get("from")), "to": to, "value_raw": str(raw),
        "value": raw / 1e18, "asset": "ETH", "token_symbol": "ETH", "token_decimals": 18,
        "is_error": int(str(r.get("isError", "0")) == "1"), "gas": _int(r.get("gas")), "gas_price": 0,
        "gas_used": _int(r.get("gasUsed")), "trace_id": trace, "log_index": -1, "source": source,
    }


def norm_token(r: dict[str, Any]) -> dict[str, Any]:
    raw = _int(r.get("value"))
    dec = _int(r.get("tokenDecimal"), -1) if str(r.get("tokenDecimal", "")).strip() != "" else -1
    li = _int(r.get("logIndex"), -1) if "logIndex" in r else -1
    h = _lower(r.get("hash"))
    return {
        "record_id": f"T:{h}:{li}" if li >= 0 else "",
        "tx_hash": h, "block_number": _int(r.get("blockNumber")), "timestamp": _int(r.get("timeStamp")),
        "tx_type": "TOKEN", "from": _lower(r.get("from")), "to": _lower(r.get("to")),
        "value_raw": str(raw), "value": _scaled(raw, dec), "asset": _lower(r.get("contractAddress")),
        "token_symbol": r.get("tokenSymbol") or "", "token_decimals": dec, "is_error": 0,
        "gas": _int(r.get("gas")), "gas_price": _int(r.get("gasPrice")), "gas_used": _int(r.get("gasUsed")),
        "trace_id": "", "log_index": li, "source": "tokentx",
    }


def norm_receipt_logs(receipt: dict[str, Any] | None, timestamp: int,
                      token_meta: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """ERC-20 `Transfer(address,address,uint256)` logs of a receipt (3 topics = ERC-20; ERC-721 has 4)."""
    if not receipt:
        return []
    out = []
    h = _lower(receipt.get("transactionHash"))
    block = _int(receipt.get("blockNumber"))
    failed = str(receipt.get("status", "0x1")) in ("0x0", "0")
    for lg in receipt.get("logs") or []:
        topics = [t.lower() for t in (lg.get("topics") or [])]
        if len(topics) != 3 or topics[0] != TRANSFER_TOPIC:
            continue
        contract = _lower(lg.get("address"))
        data = lg.get("data") or "0x"
        raw = int(data, 16) if data not in ("0x", "") else 0
        meta = token_meta.get(contract, {})
        dec = int(meta.get("decimals", -1)) if meta.get("decimals") is not None else -1
        li = _int(lg.get("logIndex"), -1)
        out.append({
            "record_id": f"T:{h}:{li}", "tx_hash": h, "block_number": block, "timestamp": timestamp,
            "tx_type": "TOKEN", "from": "0x" + topics[1][-40:], "to": "0x" + topics[2][-40:],
            "value_raw": str(raw), "value": _scaled(raw, dec), "asset": contract,
            "token_symbol": meta.get("symbol", ""), "token_decimals": dec, "is_error": int(failed),
            "gas": 0, "gas_price": 0, "gas_used": _int(receipt.get("gasUsed")), "trace_id": "",
            "log_index": li, "source": "receipt",
        })
    return out


def _multiset_merge(lists: Iterable[list[dict[str, Any]]], keyf) -> list[dict[str, Any]]:
    """Union of several record lists treating identical keys as a multiset (max multiplicity)."""
    best: dict[Any, list[dict[str, Any]]] = {}
    for recs in lists:
        groups: dict[Any, list[dict[str, Any]]] = defaultdict(list)
        for r in recs:
            groups[keyf(r)].append(r)
        for k, rs in groups.items():
            if len(rs) > len(best.get(k, [])):
                best[k] = rs
    out = []
    for k, rs in best.items():
        for i, r in enumerate(rs):
            r = dict(r)
            if not r["record_id"]:
                digest = hashlib.sha1(repr(k).encode()).hexdigest()[:12]  # deterministic across runs
                r["record_id"] = f"{r['tx_type'][0]}:{r['tx_hash']}:m{digest}:{i}"
            out.append(r)
    return out


class CaseNormalizer:
    """Turns the raw files of one case into the normalized transfer table."""

    def __init__(self):
        self.eoa: dict[str, dict] = {}
        self.internal_by_hash: dict[str, list[dict]] = {}       # authoritative by-hash
        self.internal_lists: list[list[dict]] = []              # address lists
        self.token_by_hash: dict[str, list[dict]] = {}          # authoritative from receipts
        self.token_lists: list[list[dict]] = []
        self.token_meta: dict[str, dict[str, Any]] = {}
        self.hash_time: dict[str, int] = {}
        self.duplicates = 0
        self._pending_receipts: dict[str, tuple[dict, int]] = {}

    # ---- ingestion -----------------------------------------------------------
    def add_txlist(self, records: list[dict]) -> None:
        for r in records:
            n = norm_eoa(r)
            if n["record_id"] in self.eoa:
                self.duplicates += 1
            self.eoa[n["record_id"]] = n
            self.hash_time[n["tx_hash"]] = n["timestamp"]

    def add_internal_list(self, records: list[dict]) -> None:
        lst = [norm_internal(r) for r in records]
        for n in lst:
            self.hash_time.setdefault(n["tx_hash"], n["timestamp"])
        self.internal_lists.append(lst)

    def add_token_list(self, records: list[dict]) -> None:
        lst = []
        for r in records:
            n = norm_token(r)
            lst.append(n)
            self.hash_time.setdefault(n["tx_hash"], n["timestamp"])
            if n["asset"] and n["token_decimals"] >= 0:
                self.token_meta.setdefault(n["asset"], {"decimals": n["token_decimals"], "symbol": n["token_symbol"]})
        self.token_lists.append(lst)

    def add_token_meta(self, contract: str, decimals: int | None, symbol: str | None) -> None:
        if decimals is not None:
            self.token_meta[contract.lower()] = {"decimals": int(decimals), "symbol": symbol or ""}

    def add_hash_enrichment(self, txhash: str, internal: list[dict] | None, receipt: dict | None,
                            timestamp: int | None = None) -> None:
        txhash = txhash.lower()
        ts = timestamp if timestamp is not None else self.hash_time.get(txhash, 0)
        if internal is not None:
            rows = []
            for i, r in enumerate(internal):
                n = norm_internal(r, source="txlistinternal_hash", parent_hash=txhash)
                if not n["timestamp"]:
                    n["timestamp"] = ts
                if not n["block_number"] and receipt:
                    n["block_number"] = _int(receipt.get("blockNumber"))
                if not n["record_id"]:
                    n["record_id"] = f"I:{txhash}:h{i}"
                rows.append(n)
            self.internal_by_hash[txhash] = rows
        if receipt is not None:
            self._pending_receipts[txhash] = (receipt, ts)

    # ---- output --------------------------------------------------------------
    def build(self) -> pd.DataFrame:
        rows: list[dict] = list(self.eoa.values())
        # INTERNAL
        rows += [r for rs in self.internal_by_hash.values() for r in rs]
        keyed, unkeyed = [], []
        for lst in self.internal_lists:
            keep = [r for r in lst if r["tx_hash"] not in self.internal_by_hash]
            keyed.append([r for r in keep if r["record_id"]])
            unkeyed.append([r for r in keep if not r["record_id"]])
        seen = {}
        for lst in keyed:
            for r in lst:
                if r["record_id"] in seen:
                    self.duplicates += 1
                seen[r["record_id"]] = r
        rows += list(seen.values())
        rows += _multiset_merge(unkeyed, lambda r: (r["tx_hash"], r["from"], r["to"], r["value_raw"]))
        # TOKEN: receipts are authoritative per hash
        for h, (receipt, ts) in self._pending_receipts.items():
            self.token_by_hash[h] = norm_receipt_logs(receipt, ts, self.token_meta)
        rows += [r for rs in self.token_by_hash.values() for r in rs]
        token_lists = [[r for r in lst if r["tx_hash"] not in self.token_by_hash] for lst in self.token_lists]
        with_li = [[r for r in lst if r["record_id"]] for lst in token_lists]
        without_li = [[r for r in lst if not r["record_id"]] for lst in token_lists]
        seen_t = {}
        for lst in with_li:
            for r in lst:
                if r["record_id"] in seen_t:
                    self.duplicates += 1
                seen_t[r["record_id"]] = r
        rows += list(seen_t.values())
        rows += _multiset_merge(without_li, lambda r: (r["tx_hash"], r["asset"], r["from"], r["to"], r["value_raw"]))

        df = pd.DataFrame(rows, columns=COLUMNS)
        if df.empty:
            return df
        # fill timestamps of receipt-derived rows from known hash times
        miss = df["timestamp"] == 0
        if miss.any():
            df.loc[miss, "timestamp"] = df.loc[miss, "tx_hash"].map(self.hash_time).fillna(0).astype(int)
        df = df.drop_duplicates("record_id")
        df = df.sort_values(["block_number", "tx_hash", "tx_type", "log_index"]).reset_index(drop=True)
        return df


def read_raw(path: Path) -> dict[str, Any]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return json.load(fh)


def write_raw(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as fh:
        json.dump(obj, fh)
    tmp.replace(path)


def normalize_case(raw_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Normalize every raw file of a case.  Returns (transfers, address_meta, report)."""
    norm = CaseNormalizer()
    meta_rows: dict[str, dict[str, Any]] = {}
    n_files = Counter()
    for f in sorted((raw_dir / "address").glob("*.json.gz")) if (raw_dir / "address").exists() else []:
        obj = read_raw(f)
        addr = obj["address"]
        m = meta_rows.setdefault(addr, {"address": addr})
        m.update({"depth": obj.get("depth"), "mode": obj.get("mode")})
        for action, payload in obj.get("actions", {}).items():
            recs = payload.get("records", [])
            n_files[action] += 1
            if action == "txlist":
                norm.add_txlist(recs)
            elif action == "txlistinternal":
                norm.add_internal_list(recs)
            elif action == "tokentx":
                norm.add_token_list(recs)
            m[f"n_{action}"] = len(recs)
            m[f"saturated_{action}"] = bool(payload.get("log", {}).get("saturated", False))
    tm_path = raw_dir / "token_meta.json"
    if tm_path.exists():
        for c, v in json.loads(tm_path.read_text()).items():
            norm.add_token_meta(c, v.get("decimals"), v.get("symbol"))
    for f in sorted((raw_dir / "hash").glob("*.json.gz")) if (raw_dir / "hash").exists() else []:
        obj = read_raw(f)
        norm.add_hash_enrichment(obj["hash"], obj.get("internal"), obj.get("receipt"), obj.get("timestamp"))
        n_files["hash"] += 1
    code_path = raw_dir / "is_contract.json"
    is_contract = json.loads(code_path.read_text()) if code_path.exists() else {}
    df = norm.build()
    for a, v in is_contract.items():
        meta_rows.setdefault(a, {"address": a})["is_contract"] = int(bool(v))
    meta = pd.DataFrame(list(meta_rows.values()))
    if not meta.empty:
        meta["saturated"] = meta[[c for c in meta.columns if c.startswith("saturated_")]].any(axis=1) \
            if any(c.startswith("saturated_") for c in meta.columns) else False
    report = {
        "files": dict(n_files),
        "transfers": int(len(df)),
        "by_type": df["tx_type"].value_counts().to_dict() if len(df) else {},
        "unique_hashes": int(df["tx_hash"].nunique()) if len(df) else 0,
        "duplicates_removed": int(norm.duplicates),
        "tokens_without_decimals": int((df["token_decimals"] < 0).sum()) if len(df) else 0,
        "failed_records": int(df["is_error"].sum()) if len(df) else 0,
    }
    return df, meta, report
