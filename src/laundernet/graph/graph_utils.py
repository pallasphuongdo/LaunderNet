"""Shared building blocks for UMDG (ETTracker) and GraphX (LaunderNet).

* `TransferPolicy`   - the small-transaction filter (0.01 ETH, token policy)
* `TransferIndex`    - fast look-ups over the normalized transfer table
* `recipient_patterns` - leaf / middle recipients inside one hash group
* `SPLabels`         - SP label look-up with terminal categories
* `ActivityOracle`   - historical transfer counts used by isTrackable
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Iterable

import pandas as pd

from ..data.normalizer import ZERO


# --------------------------------------------------------------------------- policy
@dataclass
class TransferPolicy:
    """Which transfers count as laundering movements.

    ETH transfers (EOA, INTERNAL) are kept iff value >= min_eth (thesis Alg. 1 l.8).
    Token transfers are NEVER compared with the ETH threshold:
      * stablecoins: kept iff amount >= stablecoin_min_units (ETTracker: $10)
      * other tokens: kept iff amount > 0 ("keep_positive") or dropped ("drop")
    Failed transactions are never kept.
    """

    min_eth: float = 0.01
    stablecoin_min_units: float = 10.0
    other_tokens: str = "keep_positive"
    stablecoins: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> "TransferPolicy":
        tp = cfg.get("token_policy", {}) or {}
        return cls(
            min_eth=float(cfg.get("min_eth", 0.01)),
            stablecoin_min_units=float(tp.get("stablecoin_min_units", 10)),
            other_tokens=str(tp.get("other_tokens", "keep_positive")),
            stablecoins={k.lower(): v for k, v in (tp.get("stablecoins") or {}).items()},
        )

    def qualifies(self, r: dict[str, Any]) -> bool:
        if int(r.get("is_error", 0)):
            return False
        if r["tx_type"] in ("EOA", "INTERNAL"):
            return float(r["value"]) >= self.min_eth
        asset = r.get("asset", "")
        if asset in self.stablecoins:
            dec = int(r.get("token_decimals", -1))
            if dec < 0:
                return False  # unknown scale: cannot apply a dollar threshold safely
            return float(r["value"]) >= self.stablecoin_min_units
        if self.other_tokens == "drop":
            return False
        return int(r.get("value_raw", "0") or 0) > 0


# --------------------------------------------------------------------------- index
class TransferIndex:
    """Index over normalized transfers (list of dict rows)."""

    def __init__(self, rows: Iterable[dict[str, Any]]):
        self.rows: list[dict[str, Any]] = list(rows)
        self.by_hash: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.out_by_addr: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.in_by_addr: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in self.rows:
            self.by_hash[r["tx_hash"]].append(r)
            self.out_by_addr[r["from"]].append(r)
            self.in_by_addr[r["to"]].append(r)
        for lst in self.out_by_addr.values():
            lst.sort(key=lambda r: (r["block_number"], r["tx_hash"]))

    @classmethod
    def from_frame(cls, df: pd.DataFrame) -> "TransferIndex":
        return cls(df.to_dict("records") if len(df) else [])

    def outgoing_after(self, address: str, block: int) -> list[dict[str, Any]]:
        """Transfers sent by `address` at or after `block` (thesis: 'extract Ω from α after b')."""
        return [r for r in self.out_by_addr.get(address, []) if r["block_number"] >= block]

    def group(self, tx_hash: str) -> list[dict[str, Any]]:
        """All EOA / internal / token transfers that share `tx_hash`."""
        return self.by_hash.get(tx_hash, [])

    def addresses(self) -> set[str]:
        return set(self.out_by_addr) | set(self.in_by_addr)


# --------------------------------------------------------------------------- patterns
def recipient_patterns(group: list[dict[str, Any]], source: str, exclude: Iterable[str] = ()) -> dict[str, set[str]]:
    """Leaf and middle recipients of a hash group (ETTracker Fig. 4b / thesis Fig. 6).

    Inside the group graph H (successful, non-zero-value transfers only):
      * leaf   : node with incoming transfers and NO outgoing transfer in H
      * middle : node with outgoing transfers whose outgoing value is less than its
                 incoming value for at least one asset (value retained -> ongoing
                 laundering).  Values are compared per asset in raw integer units, so
                 ETH and token amounts are never mixed.
    The source address, the zero address and `exclude` are never returned.
    """
    skip = {source, ZERO, ""} | set(exclude)
    inflow: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    outflow: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    has_in, has_out = set(), set()
    for r in group:
        if int(r.get("is_error", 0)):
            continue
        v = int(r.get("value_raw", "0") or 0)
        if v <= 0:
            continue  # zero-value calls (e.g. ERC-20 transfer() call to the token contract) move no funds
        asset = r.get("asset", "ETH")
        inflow[r["to"]][asset] += v
        outflow[r["from"]][asset] += v
        has_in.add(r["to"])
        has_out.add(r["from"])
    leaf, middle = set(), set()
    for node in has_in:
        if node in skip:
            continue
        if node not in has_out:
            leaf.add(node)
        elif any(outflow[node].get(a, 0) < inflow[node][a] for a in inflow[node]):
            middle.add(node)
    return {"leaf": leaf, "middle": middle}


# --------------------------------------------------------------------------- labels
class SPLabels:
    """Address -> SP category (only real SP categories; Unknown/Hacker excluded)."""

    def __init__(self, labels: dict[str, str] | None = None, names: dict[str, str] | None = None,
                 terminal_categories: Iterable[str] = ("Mixer", "CrossChain", "CEX")):
        self.labels = {k.lower(): v for k, v in (labels or {}).items()}
        self.names = {k.lower(): v for k, v in (names or {}).items()}
        self.terminal = set(terminal_categories)

    def category(self, address: str) -> str | None:
        return self.labels.get(address)

    def is_sp(self, address: str) -> bool:
        return address in self.labels

    def is_terminal(self, address: str) -> bool:
        return self.labels.get(address) in self.terminal

    def __len__(self) -> int:
        return len(self.labels)


# --------------------------------------------------------------------------- activity
class ActivityOracle:
    """Historical transfer counts of addresses (from crawl metadata).

    count(a) returns (n, saturated).  `saturated=True` means the probe hit the cap
    (more than cap records of at least one type exist): n is then a lower bound.
    Addresses never crawled return (None, False).
    """

    def __init__(self, meta: pd.DataFrame | None = None):
        self.counts: dict[str, tuple[int, bool]] = {}
        if meta is not None and len(meta):
            cols = [c for c in ("n_txlist", "n_txlistinternal", "n_tokentx") if c in meta.columns]
            for row in meta.to_dict("records"):
                if not isinstance(row.get("mode"), str) or not row.get("mode"):
                    continue  # metadata-only row (e.g. contract flag): address was never crawled
                n = 0
                for c in cols:
                    v = row.get(c)
                    n += int(v) if v == v and v is not None else 0   # NaN-safe
                sat = str(row.get("saturated", False)).lower() in ("true", "1")
                self.counts[row["address"]] = (n, sat)

    def count(self, address: str) -> tuple[int | None, bool]:
        return self.counts.get(address, (None, False))


# --------------------------------------------------------------------------- fan-out / dust filter
@dataclass
class FanoutFilter:
    """Marks low-value recipients of high-fan-out distributions as NON-PROPAGATING.

    Nothing is deleted: the transfers stay in G_flow/EMDG as evidence, the
    recipient keeps its node with `fanout_filtered=1` and a reason, but it is not
    enqueued, not counted as an ML address and (optionally) not used by the
    suspicion network.

    A recipient r of processed address α is filtered when
      (a) it is a LEAF of a hash group with more than `max_recipients_per_hash`
          distinct recipients, or α sent to more than `max_recipients_per_source`
          distinct recipients overall (airdrop / dust fan-out), AND
      (b) EVERY transfer r received in that context is dust, asset-aware:
            ETH         value < min_leaf_eth
            stablecoin  units < min_leaf_stable_units
            other token share of α's total of that token in the context < min_leaf_token_share,
                      or (uniform_airdrop_as_dust) the hash sends the IDENTICAL amount of
                      that token to more than max_recipients_per_hash recipients — the
                      airdrop signature; stablecoins are judged only by their unit threshold
          (a token amount is never compared with an ETH threshold).
    Middle recipients (which forward funds) and recipients of any non-dust
    transfer always keep propagating, so legitimate multi-recipient transfers of
    real value are not removed.
    """

    enabled: bool = True
    max_recipients_per_hash: int = 20
    max_recipients_per_source: int = 200
    min_leaf_eth: float = 0.1
    min_leaf_stable_units: float = 100.0
    min_leaf_token_share: float = 0.001
    uniform_airdrop_as_dust: bool = True
    stablecoins: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> "FanoutFilter":
        f = cfg.get("fanout_filter", {}) or {}
        stable = {k.lower(): v for k, v in ((cfg.get("token_policy", {}) or {}).get("stablecoins") or {}).items()}
        return cls(enabled=bool(f.get("enabled", False)),
                   max_recipients_per_hash=int(f.get("max_recipients_per_hash", 20)),
                   max_recipients_per_source=int(f.get("max_recipients_per_source", 200)),
                   min_leaf_eth=float(f.get("min_leaf_eth", 0.1)),
                   min_leaf_stable_units=float(f.get("min_leaf_stable_units", 100.0)),
                   min_leaf_token_share=float(f.get("min_leaf_token_share", 0.001)),
                   uniform_airdrop_as_dust=bool(f.get("uniform_airdrop_as_dust", True)),
                   stablecoins=stable)

    def _is_dust(self, r: dict[str, Any], asset_total: dict[str, float],
                 uniform: set[tuple[str, str, str]] = frozenset()) -> bool:
        asset = r.get("asset", "ETH")
        val = float(r.get("value", 0.0))
        if r["tx_type"] in ("EOA", "INTERNAL") or asset == "ETH":
            return val < self.min_leaf_eth
        if asset in self.stablecoins and int(r.get("token_decimals", -1)) >= 0:
            return val < self.min_leaf_stable_units
        if self.uniform_airdrop_as_dust and (r["tx_hash"], asset, str(r.get("value_raw"))) in uniform:
            return True
        tot = asset_total.get(asset, 0.0)
        raw = float(int(r.get("value_raw", "0") or 0))
        return tot > 0 and raw / tot < self.min_leaf_token_share

    def classify(self, source: str, groups: dict[str, list[dict[str, Any]]],
                 patterns: dict[str, dict[str, set[str]]]) -> dict[str, dict[str, Any]]:
        """Return {recipient: {reason, transfers, eth_value, ...}} for filtered recipients of `source`."""
        if not self.enabled:
            return {}
        all_recipients: set[str] = set()
        for p in patterns.values():
            all_recipients |= p["leaf"] | p["middle"]
        source_fanout = len(all_recipients) > self.max_recipients_per_source
        received: dict[str, list[dict[str, Any]]] = defaultdict(list)
        asset_total: dict[str, float] = defaultdict(float)
        contexts: dict[str, set[str]] = defaultdict(set)
        for h, grp in groups.items():
            pat = patterns[h]
            hash_fanout = len(pat["leaf"] | pat["middle"]) > self.max_recipients_per_hash
            for r in grp:
                if int(r.get("is_error", 0)) or int(r.get("value_raw", "0") or 0) <= 0:
                    continue
                if r["tx_type"] == "TOKEN":
                    asset_total[r["asset"]] += float(int(r["value_raw"]))
                if r["to"] in pat["leaf"] or r["to"] in pat["middle"]:
                    received[r["to"]].append(r)
                    if r["to"] in pat["leaf"]:
                        if hash_fanout:
                            contexts[r["to"]].add("hash_fanout")
                        if source_fanout:
                            contexts[r["to"]].add("source_fanout")
                    else:
                        contexts[r["to"]].add("middle")
        # airdrop signature: identical token amount to > max_recipients_per_hash recipients in one hash
        uniform: set[tuple[str, str, str]] = set()
        for h, grp in groups.items():
            cnt: dict[tuple[str, str, str], set[str]] = defaultdict(set)
            for r in grp:
                if r["tx_type"] == "TOKEN" and r.get("asset") not in self.stablecoins and not int(r.get("is_error", 0)):
                    cnt[(h, r["asset"], str(r["value_raw"]))].add(r["to"])
            uniform |= {k for k, v in cnt.items() if len(v) > self.max_recipients_per_hash}
        out: dict[str, dict[str, Any]] = {}
        for rcpt, recs in received.items():
            ctx = contexts.get(rcpt, set())
            if "middle" in ctx or not (ctx & {"hash_fanout", "source_fanout"}):
                continue
            if all(self._is_dust(r, asset_total, uniform) for r in recs):
                out[rcpt] = {"reason": "+".join(sorted(ctx)) + ":dust", "transfers": len(recs),
                             "eth_value": float(sum(r["value"] for r in recs if r["tx_type"] in ("EOA", "INTERNAL"))),
                             "token_transfers": sum(1 for r in recs if r["tx_type"] == "TOKEN"),
                             "hashes": sorted({r["tx_hash"] for r in recs})}
        return out
