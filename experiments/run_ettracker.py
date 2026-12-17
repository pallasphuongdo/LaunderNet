"""ETTracker baseline (UMDG, w/o SPD-GNN) on the shared normalized dataset."""
import sys

from _common import run

if __name__ == "__main__":
    sys.exit(run(["normalize"], ["run-ettracker"]))
