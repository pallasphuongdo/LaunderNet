"""Experiment E: evaluate all methods (P/R/F1/MCR/Expansion), ablation, aggregated report and figures.
Run after run_laundernet.py, run_ettracker.py and run_denseflow.py."""
import sys

from _common import run

if __name__ == "__main__":
    sys.exit(run(["compare"], ["report"]))
