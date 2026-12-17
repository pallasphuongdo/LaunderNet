"""Offline end-to-end demo on SYNTHETIC data (no API key, no network).

Purpose: verify that every pipeline stage runs and produces its outputs after
installation.  It writes into ./demo_synthetic/ (never into data/ or results/).
The numbers it prints are NOT experimental results.

    python scripts/run_synthetic_demo.py                    # writes ./demo_synthetic/
    python scripts/run_synthetic_demo.py --root /tmp/demo   # any new/empty folder
"""
from __future__ import annotations

import sys
from pathlib import Path

import httpx

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "tests"))
sys.path.insert(0, str(PROJECT / "src"))

from synthetic_world import setup_demo_root  # noqa: E402

from laundernet import cli, pipeline  # noqa: E402


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Offline synthetic demo")
    ap.add_argument("--root", default=str(PROJECT / "demo_synthetic"), help="demo output folder (must be new or empty)")
    root = Path(ap.parse_args().root)
    if root.exists() and any(root.iterdir()):
        print(f"{root} is not empty: delete it or pass --root <new folder> (stale demo state is not reused)")
        return 2
    root.mkdir(parents=True, exist_ok=True)
    world, mock = setup_demo_root(root, PROJECT)
    ctx = pipeline.Context.create(root)
    transport = httpx.MockTransport(mock)
    for case in ctx.cases:
        rep = pipeline.fetch(ctx, case, resume=True, transport=transport)
        print(f"[{case}] crawl status: {rep['final_status']}")
    r = ["--root", str(root)]
    for cmd in (["run-laundernet", "--all-cases"], ["run-ettracker", "--all-cases"], ["run-baselines", "--all-cases"],
                ["compare", "--all-cases"], ["fanout-sensitivity", "--case", "HarvestFinance"],
                ["report-rq1", "--all-cases"], ["report", "--all-cases"]):
        print("\n$ python -m laundernet.cli", " ".join(r + cmd))
        code = cli.main(r + cmd)
        if code:
            return code
    print(f"\nSynthetic demo finished. Outputs: {root / 'results'}  (synthetic — not experimental results)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
