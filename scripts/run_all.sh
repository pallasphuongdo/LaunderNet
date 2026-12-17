#!/usr/bin/env bash
# Full RQ1 experiment on already-fetched data: LaunderNet + all baselines.
set -euo pipefail
cd "$(dirname "$0")/.."

# LaunderNet: normalize, GraphX (initial), SP-Graphs, SPD-GNN train/eval/predict,
# updated GraphX + EMDG, suspicion scores, dense subgraph, max flow
python -m laundernet.cli run-laundernet --all-cases

# ETTracker baseline (UMDG on the same normalized data)
python -m laundernet.cli run-ettracker --all-cases

# DenseFlow and DenseFlow+ baselines (same normalized data)
python -m laundernet.cli run-baselines --all-cases
