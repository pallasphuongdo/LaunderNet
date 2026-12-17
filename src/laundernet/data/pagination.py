"""Complete-history retrieval under Etherscan's 10,000-record result window.

Strategy (block-range cursoring)
--------------------------------
Etherscan answers at most `page * offset <= 10000` records per query.  We always
request page=1 with offset=window, sorted ascending by block.  If the answer is
"full" (== window records) the history may continue, so we:

1. drop the records of the LAST returned block from this batch (that block may
   be only partially included), and
2. re-query from that block (inclusive).

Every block is therefore read completely exactly once.  If one single block
holds >= window records for the address, the window cannot be split any further:
the page log marks the range as `unsplittable` and the address is INCOMPLETE.
A history is COMPLETE when the last query returned fewer than `window` records.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .etherscan_client import EtherscanClient


@dataclass
class PageLog:
    action: str
    address: str
    mode: str                     # "full" | "probe"
    start_block: int
    end_block: int
    queries: list[dict[str, Any]] = field(default_factory=list)
    complete: bool = False        # pagination verified to the end of the range
    saturated: bool = False       # probe only: more than `cap` records exist
    unsplittable_blocks: list[int] = field(default_factory=list)
    records: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action, "address": self.address, "mode": self.mode,
            "start_block": self.start_block, "end_block": self.end_block,
            "queries": self.queries, "complete": self.complete, "saturated": self.saturated,
            "unsplittable_blocks": self.unsplittable_blocks, "records": self.records,
        }


def _block(rec: dict[str, Any]) -> int:
    return int(rec.get("blockNumber") or 0)


async def fetch_full_history(client: EtherscanClient, action: str, address: str,
                             start_block: int, end_block: int, window: int = 10000) -> tuple[list[dict], PageLog]:
    log = PageLog(action, address, "full", start_block, end_block)
    out: list[dict] = []
    cursor = start_block
    while True:
        batch = await client.account_list(action, address=address, startblock=cursor, endblock=end_block,
                                          page=1, offset=window, sort="asc")
        log.queries.append({"startblock": cursor, "endblock": end_block, "returned": len(batch)})
        if len(batch) < window:
            out.extend(batch)
            log.complete = True
            break
        last = _block(batch[-1])
        if last <= cursor:
            # the whole window is a single block: cannot be split with block ranges
            out.extend(batch)
            log.unsplittable_blocks.append(cursor)
            log.complete = False
            break
        out.extend(r for r in batch if _block(r) < last)
        cursor = last
    log.records = len(out)
    return out, log


async def fetch_probe(client: EtherscanClient, action: str, address: str, cap: int,
                      end_block: int) -> tuple[list[dict], PageLog]:
    """Fetch at most cap+1 records of the address' ALL-TIME history.

    If <= cap records come back, they are the complete history (verified because
    the answer is shorter than requested).  Otherwise the address is saturated
    (high-activity) and only the first cap+1 records are kept as a probe.
    """
    log = PageLog(action, address, "probe", 0, end_block)
    batch = await client.account_list(action, address=address, startblock=0, endblock=end_block,
                                      page=1, offset=cap + 1, sort="asc")
    log.queries.append({"startblock": 0, "endblock": end_block, "returned": len(batch)})
    log.saturated = len(batch) > cap
    log.complete = not log.saturated
    log.records = len(batch)
    return batch, log
