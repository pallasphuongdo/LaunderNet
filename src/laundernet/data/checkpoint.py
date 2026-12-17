"""Crawl checkpoint (data/raw/{case}/checkpoint.json).

Resume model: every successful API answer is cached on disk and every finished
address / hash is written to its own raw file.  Re-running `fetch --resume`
replays the deterministic crawl plan; finished units are loaded from their raw
files and cached requests are served from the cache, so no completed work is
repeated.  The checkpoint additionally freezes the block range and keeps the
statistics that the crawl report needs.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ..utils.timing import read_json, write_json


@dataclass
class CrawlCheckpoint:
    case: str
    start_block: int | None = None
    end_block: int | None = None
    max_depth: int = 2
    depth_completed: int = -1
    frontier: dict[str, int] = field(default_factory=dict)       # address -> depth (pending)
    visited: dict[str, dict[str, Any]] = field(default_factory=dict)  # address -> {depth, mode, ok}
    enriched_hashes: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)          # task key -> error
    skipped_sp: int = 0
    skipped_saturated: int = 0
    queue_total: int = 0
    queue_limit_hit: bool = False
    elapsed_seconds: float = 0.0
    sessions: list[dict[str, Any]] = field(default_factory=list)
    status_note: str = ""

    @classmethod
    def load(cls, path: Path, case: str) -> "CrawlCheckpoint":
        data = read_json(path)
        if not data:
            return cls(case=case)
        known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**known)

    def save(self, path: Path) -> None:
        write_json(path, asdict(self))

    def start_session(self) -> None:
        self.sessions.append({"started": int(time.time())})

    def end_session(self, seconds: float, requests: int) -> None:
        if self.sessions:
            self.sessions[-1].update({"ended": int(time.time()), "seconds": round(seconds, 1), "requests": requests})
        self.elapsed_seconds += seconds
