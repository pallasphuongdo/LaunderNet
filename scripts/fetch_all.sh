#!/usr/bin/env bash
# Crawl Etherscan for the seven cases (resumable: just run it again after an interruption).
set -euo pipefail
cd "$(dirname "$0")/.."

# Fetch all seven cases (checkpointed; cached answers are never requested twice)
python -m laundernet.cli fetch --all-cases --resume

# Independently re-validate completeness; exit code 3 means at least one case is not COMPLETE
python -m laundernet.cli validate-data --all-cases || echo "WARNING: some cases are not COMPLETE - see data/raw/<case>/crawl_report.json"
