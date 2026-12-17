"""Shared helper: run CLI commands in order and stop at the first failure."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from laundernet import cli  # noqa: E402


def run(*commands: list[str]) -> int:
    extra = sys.argv[1:] or ["--all-cases"]          # e.g. --case BitmartHack
    for cmd in commands:
        print("\n$ python -m laundernet.cli", " ".join(cmd + extra), flush=True)
        code = cli.main(cmd + extra)
        if code:
            return code
    return 0
