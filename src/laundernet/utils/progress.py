"""Progress display with rolling-average speed and ETA.

Used by the crawler (unit = API request) and by SPD-GNN training (unit = epoch).
Estimates come from measured completion times only; nothing is hard-coded.
"""
from __future__ import annotations

import sys
import time
from collections import deque
from datetime import datetime, timedelta
from typing import Callable, TextIO

from .timing import fmt_hms


class RollingRate:
    """Units/second over the last `window` completions (falls back to the global rate)."""

    def __init__(self, window: int = 50, clock: Callable[[], float] = time.monotonic):
        self.window = max(2, int(window))
        self.clock = clock
        self.stamps: deque[float] = deque(maxlen=self.window)
        self.start = clock()
        self.count = 0

    def tick(self, n: int = 1) -> None:
        now = self.clock()
        for _ in range(n):
            self.stamps.append(now)
        self.count += n

    def rate(self) -> float:
        if len(self.stamps) >= 2:
            span = self.stamps[-1] - self.stamps[0]
            if span > 0:
                return (len(self.stamps) - 1) / span
        elapsed = self.clock() - self.start
        return self.count / elapsed if elapsed > 0 else 0.0


class ProgressReporter:
    """Prints a multi-line progress block like:

        [AscendEXHacker] Crawling external transactions
        Progress: 62%
        Completed requests: 310 / 500
        ...
    """

    def __init__(
        self,
        title: str,
        total: int,
        unit: str = "requests",
        window: int = 50,
        interval: float = 2.0,
        stream: TextIO | None = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.title = title
        self.total = max(0, int(total))
        self.unit = unit
        self.interval = interval
        self.stream = stream or sys.stderr
        self.clock = clock
        self.rate = RollingRate(window, clock)
        self.completed = 0
        self.items = 0  # e.g. transactions retrieved
        self.t0 = clock()
        self._last_print = 0.0
        self.subtitle = ""

    def add_total(self, n: int) -> None:
        self.total += max(0, int(n))

    def update(self, n: int = 1, items: int = 0, subtitle: str | None = None, force: bool = False) -> None:
        self.completed += n
        self.items += items
        if n:
            self.rate.tick(n)
        if subtitle is not None:
            self.subtitle = subtitle
        now = self.clock()
        if force or now - self._last_print >= self.interval:
            self._last_print = now
            self.stream.write(self.render() + "\n")
            self.stream.flush()

    def eta_seconds(self) -> float | None:
        remaining = max(0, self.total - self.completed)
        r = self.rate.rate()
        if remaining == 0:
            return 0.0
        if r <= 0:
            return None
        return remaining / r

    def snapshot(self) -> dict:
        elapsed = self.clock() - self.t0
        eta = self.eta_seconds()
        return {
            "completed": self.completed,
            "total": self.total,
            "remaining": max(0, self.total - self.completed),
            "items": self.items,
            "rate_per_sec": round(self.rate.rate(), 3),
            "elapsed_seconds": round(elapsed, 1),
            "eta_seconds": None if eta is None else round(eta, 1),
        }

    def render(self) -> str:
        s = self.snapshot()
        pct = 100.0 * s["completed"] / s["total"] if s["total"] else 100.0
        eta = s["eta_seconds"]
        finish = (datetime.now() + timedelta(seconds=eta)).strftime("%H:%M:%S") if eta is not None else "unknown"
        head = f"{self.title}" + (f" — {self.subtitle}" if self.subtitle else "")
        return (
            f"{head}\n"
            f"  Progress: {pct:.0f}%\n"
            f"  Completed {self.unit}: {s['completed']:,} / {s['total']:,}  (remaining {s['remaining']:,})\n"
            f"  Transactions retrieved: {s['items']:,}\n"
            f"  Request speed: {s['rate_per_sec']:.2f} {self.unit}/sec\n"
            f"  Elapsed time: {fmt_hms(s['elapsed_seconds'])}\n"
            f"  Estimated remaining time: {fmt_hms(eta)}\n"
            f"  Estimated completion: {finish}"
        )


class EpochETA:
    """Average-epoch-time based ETA for training loops."""

    def __init__(self, total_epochs: int, clock: Callable[[], float] = time.monotonic):
        self.total = total_epochs
        self.clock = clock
        self.t0 = clock()
        self.durations: list[float] = []

    def record(self, seconds: float) -> None:
        self.durations.append(seconds)

    @property
    def avg(self) -> float:
        return sum(self.durations) / len(self.durations) if self.durations else 0.0

    def elapsed(self) -> float:
        return self.clock() - self.t0

    def remaining(self, epochs_done: int) -> float:
        return self.avg * max(0, self.total - epochs_done)

    def total_estimate(self, epochs_done: int) -> float:
        return self.elapsed() + self.remaining(epochs_done)
