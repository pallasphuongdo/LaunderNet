#!/usr/bin/env bash
# Evaluation (Experiment E), ablation (Experiment C), aggregated reports and figures.
set -euo pipefail
cd "$(dirname "$0")/.."

# Precision, Recall, F1, MCR and Expansion Rate per case and method, plus ablation
python -m laundernet.cli compare --all-cases

# Laundering-stage coverage: does each method reach placement / layering / integration?
python -m laundernet.cli stage-coverage --all-cases

# Ground-truth audit (Reference A vs Reference B, coverage of the input data)
python -m laundernet.cli gt-audit --all-cases

# HarvestFinance fan-out filter sensitivity analysis
python -m laundernet.cli fanout-sensitivity --case HarvestFinance

# Consolidated RQ1 report (11 methods, macro/micro averages) -> reports/rq1_experimental_evaluation.md
python -m laundernet.cli report-rq1 --all-cases

# Aggregate CSV/JSON over the eleven cases and draw all figures
python -m laundernet.cli report --all-cases