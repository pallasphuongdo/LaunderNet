# Reproducibility

## What was verified in development, and what was not
| Item | Status |
|---|---|
| 57 unit + integration tests (`pytest`) | **pass** on CPU: Python 3.13, torch 2.15 (CPU), torch_geometric 2.8.1, ortools 9.15, pandas 3.0, networkx 3.7 |
| Full CLI pipeline (fetch → report) on the mocked Etherscan API with synthetic data | **pass** (`tests/test_integration.py`, `scripts/run_synthetic_demo.py`) |
| `fetch-references`, `build-sp-dataset`, `derive-seeds`, `build-ground-truth` on the real ETTracker files | **run**: counts match ETTracker Table 1 / Table 5; seeds match `cases.yaml` |
| Live Etherscan crawl of the seven cases | **not run**: the development sandbox had no API key and no network route to api.etherscan.io. `tests/test_integration.py::test_live_etherscan_small` runs when `ETHERSCAN_API_KEY` is set |
| SPD-GNN on an RTX 4090 | **not run** (no GPU in development). The code selects CUDA automatically; `check-environment` reports the device |

Consequently **no experimental numbers are reported in this repository**. All results must be produced by running the pipeline.

## Recommended GPU installation
`torch==2.5.1` with CUDA 12.4 wheels (`--index-url https://download.pytorch.org/whl/cu124`) and `torch_geometric>=2.6` on Python 3.10 or 3.11. An RTX 4090 needs NVIDIA driver ≥ 550 for CUDA 12.4. `torch_geometric`'s `GATConv` needs no compiled extensions (`torch-scatter` / `torch-sparse` are optional), which keeps the install a pure `pip` step.

**Why PyG and not DGL:** ETTracker's code uses DGL, but DGL stopped publishing wheels for recent PyTorch/CUDA versions. The layer used here is the same GAT formulation (Veličković et al.), so the swap does not change the model.

## Determinism
* Seeds: `spd_gnn.yaml: train.seed` (torch, numpy, data split and loader generator) and `experiment.yaml: random_seed`. Figure layouts use fixed seeds.
* Crawl: the block range is frozen in `checkpoint.json` at the first fetch, and every API answer is cached under `data/cache/etherscan/`. Re-running the pipeline on the same raw data gives identical normalized tables and graphs. GPU training can still vary in the last digits (cuDNN / atomic operations).
* Record IDs are deterministic (SHA-1 based, not Python `hash`).

## What gets recorded
* `results/training/spd_gnn_training.json`: environment (library versions, GPU name, CUDA version), full SPD-GNN config, split roots, per-epoch history.
* `results/graph/{case}/*_stats.json`: tracker parameters (depth, queue limit, trackability mode), stop reason, counts and runtime.
* `data/raw/{case}/crawl_report.json`: block range, session history, request statistics, completeness status.
* `reference/ettracker/provenance.json`: repository and commit of the downloaded reference files.
* `data/labels/sp_dataset_report.json`: label provenance counts and limitations.

## Re-running from scratch
Delete `data/processed`, `data/graphs`, `results` and `checkpoints`, then run `scripts/run_all.sh` and `scripts/evaluate_all.sh`. Raw data and the cache are reused, so no API calls are made.

## Corrected run
* Every derived output goes to `results/<run>/` with a `config_snapshot/`. Earlier results are imported read-only with `import-baseline`.
* SPD-GNN: `training/split_manifest.json` is the only split; it is used by both training and evaluation. Each fold checkpoint stores weights, optimizer state, configs, feature schema, label mapping, standardiser, threshold, pos weights, seed, fold and dataset SHA-256. `evaluate-spd-gnn` recomputes every fold from the checkpoint and exits 4 on any mismatch.
* Tests: `pytest` → 73 passed, 1 skipped (live API). `tests/test_regression.py` covers the 16 required regression checks together with `tests/test_spd_gnn.py`.
