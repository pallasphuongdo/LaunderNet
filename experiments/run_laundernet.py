"""Experiments A-D for LaunderNet on fetched data: GraphX/EMDG, SPD-GNN, suspicion, dense subgraph, max flow.

    python experiments/run_laundernet.py                 # all seven cases
    python experiments/run_laundernet.py --case BitmartHack
"""
import sys

from _common import run

if __name__ == "__main__":
    sys.exit(run(["run-laundernet"]))
