"""Timing, peak-memory and environment recording helpers."""
from __future__ import annotations

import json
import platform
import time
import tracemalloc
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator


def fmt_hms(seconds: float | None) -> str:
    if seconds is None or seconds != seconds or seconds == float("inf"):
        return "--:--:--"
    seconds = max(0, int(round(seconds)))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


@dataclass
class StageTimer:
    """Collects wall time and peak Python heap memory per pipeline stage."""

    records: dict[str, dict[str, float]] = field(default_factory=dict)

    @contextmanager
    def stage(self, name: str, track_memory: bool = True) -> Iterator[None]:
        started_tracing = False
        if track_memory and not tracemalloc.is_tracing():
            tracemalloc.start()
            started_tracing = True
        if tracemalloc.is_tracing():
            tracemalloc.reset_peak()
        t0 = time.perf_counter()
        try:
            yield
        finally:
            elapsed = time.perf_counter() - t0
            peak = tracemalloc.get_traced_memory()[1] if tracemalloc.is_tracing() else 0
            if started_tracing:
                tracemalloc.stop()
            self.records[name] = {"seconds": round(elapsed, 4), "peak_python_mb": round(peak / 2**20, 3)}

    def to_dict(self) -> dict[str, dict[str, float]]:
        return dict(self.records)


def process_peak_rss_mb() -> float | None:
    """Peak resident set size of this process (Linux/macOS)."""
    try:
        import resource

        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return round(r / 1024 if platform.system() == "Linux" else r / 2**20, 2)
    except Exception:  # pragma: no cover - platform specific
        return None


def environment_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
    }
    for mod in ("numpy", "pandas", "networkx", "torch", "torch_geometric", "sklearn", "ortools", "httpx", "yaml"):
        try:
            m = __import__(mod)
            info[f"{mod}_version"] = getattr(m, "__version__", "unknown")
        except Exception:
            info[f"{mod}_version"] = None
    try:
        import torch

        info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            info["gpu_name"] = torch.cuda.get_device_name(0)
            info["gpu_total_mb"] = round(torch.cuda.get_device_properties(0).total_memory / 2**20)
            info["cuda_version"] = torch.version.cuda
    except Exception:
        info["cuda_available"] = False
    return info


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, default=_json_default, sort_keys=False)
    tmp.replace(path)


def read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _json_default(o: Any) -> Any:
    try:
        import numpy as np

        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
    except Exception:
        pass
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"Object of type {type(o).__name__} is not JSON serializable")
