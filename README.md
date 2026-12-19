# LaunderNet — Research Question 1

**Comprehensive Ethereum money-laundering detection, from the original source account to the terminal service provider.**

This repository implements RQ1 of the LaunderGuard thesis proposal: the **LaunderNet** detection engine with its three research subpoints, evaluated on 11 Ethereum heist cases against ETTracker, DenseFlow and DenseFlow+. RQ2 (zk-GraphSecure, privacy-preserving components) is **not** part of this project.

> No experimental results are shipped. Every number in `results/` is produced on your machine from Etherscan data. See [Reproducibility](#23-reproducibility-instructions) for what has and has not been verified.

---

## 1. Project introduction
Launderers move stolen ETH through many intermediate accounts and through service providers (SPs) such as DEXs, bridges, mixers and exchanges. One smart-contract call can trigger many internal ETH and token transfers inside a single transaction. Transaction-level trackers lose the trail there, and taint analysis floods investigators with unrelated users. LaunderNet does three things:
1. reconstructs the complete fund flow across transfer types and across SPs (GraphX / EMDG);
2. scores how suspicious each reached account is (topological, temporal and monetary suspicion);
3. extracts the dense core laundering gang and the exact max-flow paths from the source account.

## 2. Research objectives
Comprehensive detection across placement, layering and integration:
* identify the original account, the intermediate laundering accounts and the terminal SPs;
* identify and categorise SPs, including unlabeled ones (SPD-GNN), and keep tracking across SPs that act as intermediaries;
* reduce false positives from unrelated legitimate transactions;
* produce interpretable, transaction-level laundering paths for investigators.

## 3. LaunderNet architecture
```
Etherscan ─► crawl ─► normalize ─► GraphX (Alg. 1) ─► SP-Graphs ─► SPD-GNN ─► updated GraphX = EMDG
                                                                                    │
            results ◄── evaluation ◄── max flow (Alg. 3) ◄── dense subgraph (Alg. 2) ◄── suspicion α β γ
```
Details are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md); every equation is mapped to its code in [docs/ALGORITHMS.md](docs/ALGORITHMS.md).

## 4. The three research subpoints
| Subpoint | What it does | Code |
|---|---|---|
| **SP1 — EMDG** | GraphX fund tracking (thesis Alg. 1): hash aggregation of EOA + internal ETH + ERC-20 transfers, leaf/middle recipients, isTrackable with an address cache, depth limit. SP-Dataset with **Formula 3**, SP-Graphs, SPD-GNN (2-layer multi-head GATConv, recall-focused loss) whose predictions feed back into GraphX. | `graph/graphx.py`, `graph/emdg.py`, `sp/` |
| **SP2 — Suspicion** | Topological α (Eq. 1), temporal β with a Gini account score and TxSpike bursts (Eqs. 2–4), monetary γ = bal·KL of 2-day ratings (Eq. 5), exponential fusion f/g (Eqs. 6–7). | `scoring/` |
| **SP3 — Core network** | Greedy dense-subgraph search with a weighted priority tree (Alg. 2), then OR-Tools max flow from the source account to every suspicious node (Alg. 3), with M = S* ∪ F and transaction-level paths. | `detection/` |

**Formula 3** is read from the thesis/ETTracker equation image: L(a) = L1(a) if L1 = L2 = L3, otherwise the label of the highest-priority source (Etherscan > XBlock > Dune). Implementation and interpretation: `src/laundernet/sp/formula3.py`; tests: `tests/test_formula3.py`.

## 5. Differences between LaunderNet and ETTracker
| | ETTracker (baseline) | LaunderNet |
|---|---|---|
| Tracking graph | UMDG (queue `(α, b)`) | GraphX (queue `(α, b, depth)`, address cache) → EMDG with node roles, SP categories, stages |
| Unlabeled SPs | `T_a > 1000` heuristic (paper's RQ1 setting) | SPD-GNN predictions fed back into tracking |
| After tracking | stops | suspicion scoring → dense core gang → max-flow paths |
| Data | **the same** normalized Etherscan dataset | **the same** normalized Etherscan dataset |

## 6. Repository structure
```
configs/        cases.yaml (exactly 7 cases), crawler, graphx, umdg, spd_gnn, suspicion, dense_subgraph, experiment
src/laundernet/ data/ graph/ sp/ scoring/ detection/ baselines/ evaluation/ utils/ pipeline.py cli.py
scripts/        setup.sh fetch_all.sh run_all.sh evaluate_all.sh run_synthetic_demo.py
experiments/    run_laundernet.py run_ettracker.py run_denseflow.py run_comparison.py
tests/          57 tests + synthetic world / mock Etherscan for offline testing
docs/           REFERENCE_ANALYSIS ARCHITECTURE ALGORITHMS DATASET EXPERIMENTS REPRODUCIBILITY
data/ results/ checkpoints/ reference/   created at run time (git-ignored)
```

## 7. Hardware requirements
Linux server with an NVIDIA RTX 4090 (24 GB). SPD-GNN uses the GPU automatically and falls back to the CPU. Graph stages run on the CPU; 16 GB+ RAM is recommended for the largest case (EasyfiHacker). Allow a few GB of disk for the raw cache.

## 8. Software requirements
Python 3.10 or 3.11; PyTorch ≥ 2.4 (recommended: 2.5.1 + CUDA 12.4, driver ≥ 550); PyTorch Geometric ≥ 2.6; numpy, pandas, networkx, scikit-learn, matplotlib, httpx, PyYAML, tqdm, OR-Tools. The full list is in `requirements.txt`. The choice of PyG over DGL is explained in [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).

## 9. Environment installation
```bash
# Create a clean Python 3.10 environment
conda create -n laundernet python=3.10 -y

# Activate it (repeat in every new terminal)
conda activate laundernet

# Install the CUDA 12.4 build of PyTorch for the RTX 4090 (do this BEFORE requirements.txt)
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124

# Install the remaining dependencies
pip install -r requirements.txt

# Install LaunderNet in editable mode so `python -m laundernet.cli` works from the project root
pip install -e .

# Verify Python/library versions, CUDA and the GPU, and that configs/cases.yaml holds exactly the 11 cases
python -m laundernet.cli check-environment

# Run the test suite (no API key needed; about 40 s on a CPU)
python -m pytest -q
```
`scripts/setup.sh` performs all installation and reference steps in one go. Run every command from the project root, or pass `--root /path/to/LaunderNet`.

## 10. Etherscan free API configuration
```bash
# Create your private .env file from the template
cp .env.example .env

# Edit .env and set ETHERSCAN_API_KEY=<your free key from https://etherscan.io/myapikey>
nano .env
```
* Only the **free** tier is used: `crawler.yaml` sets 2.8 requests/s (the limit is 3/s) and stops cleanly before 100,000 requests per day.
* The API key is never written to the cache or to reports.
* **Etherscan is the only blockchain data source.** No Alchemy, Infura, QuickNode, Moralis, Dune or XBlock calls exist in the code.

## 11. The 11 experimental cases
AscendEXHacker, BitmartHack, CreamFinance, EasyfiHacker, HarvestFinance, NexusMutualHacker, VulcanForged, PlusTokenPonzi, BybitExploiter, FakeMetadiumPresale, UpbitHack. They are fixed in `configs/cases.yaml`; any change is rejected before a command runs. Seeds and start times are derived reproducibly from ETTracker's published results ([docs/DATASET.md](docs/DATASET.md)).

```bash
# Download ETTracker reference files (SP-Dataset + the 11 TrackResult graphs) from a pinned commit
python -m laundernet.cli fetch-references

# Build the SP label table with Formula 3 (input: reference SP-Dataset + optional data/labels/sources/*.csv;
# output: data/labels/sp_dataset.csv.gz and sp_dataset_report.json)
python -m laundernet.cli build-sp-dataset

# Re-derive each case's seed address and start time and check them against configs/cases.yaml
python -m laundernet.cli derive-seeds --all-cases

# Write the pseudo-ground-truth ML address lists to data/labels/<case>/ground_truth.csv
python -m laundernet.cli build-ground-truth --all-cases
```

## 12. Data acquisition
```bash
# Crawl Etherscan for all 11 cases (output: data/raw/<case>/ and data/raw/<case>/crawl_report.json)
python -m laundernet.cli fetch --all-cases

# Crawl one case only
python -m laundernet.cli fetch --case AscendEXHacker

# Resume an interrupted crawl (the default; saved successful work is reused and failed requests are retried)
python -m laundernet.cli fetch --case AscendEXHacker --resume
```
During crawling the progress block is printed every 2 s:
```
[AscendEXHacker] Crawling address histories (depth 1, probe)
  Progress: 62%
  Completed requests: 310 / 500  (remaining 190)
  Transactions retrieved: 125,430
  Request speed: 2.78 requests/sec
  Elapsed time: 00:01:51
  Estimated remaining time: 00:01:08
  Estimated completion: 14:32:15
```
(The values above are illustrative.) Speed and ETA use a rolling average over the last 50 requests. The total grows as new frontier addresses are discovered.

What is fetched: the full history of each seed from its start block; a 2,001-record probe of every leaf/middle recipient up to depth 2 (≤ 2,000 records means that probe is the complete history); internal transfers and receipt logs for every qualifying outgoing transaction hash; and contract flags. The data are fetched **once** and used by every method.

## 13. Crawling completeness verification
```bash
# Re-check every case from the raw files and rewrite crawl_report.json (exit code 3 if any case is not COMPLETE)
python -m laundernet.cli validate-data --all-cases
```
Each `crawl_report.json` contains:
* counts of addresses and of external, internal and token transfers;
* unique hashes, duplicates, failed and retried requests, and missing records;
* the pagination status, duration, sessions and problems;
* a `final_status` of **COMPLETE / INCOMPLETE / FAILED**.

COMPLETE is only given when pagination of every full history is verified, no request group failed, the frontier is exhausted, and no record lacks its hash, block or timestamp. High-activity addresses (more than 2,000 transfers) are listed as probe-only, because neither framework tracks them by design (ETTracker §4.3).

## 14. Graph construction
```bash
# Normalize raw records into the shared transfer table (output: data/processed/<case>/transfers.csv.gz)
python -m laundernet.cli normalize --all-cases

# ETTracker baseline: UMDG tracking on the shared data (output: data/graphs/umdg/<case>/)
python -m laundernet.cli build-umdg --all-cases

# LaunderNet GraphX + EMDG. Without SPD-GNN predictions this builds the initial graph
# (data/graphs/graphx_initial/); with predictions it also builds the updated graph (data/graphs/graphx/)
python -m laundernet.cli build-graphx --all-cases

# SP-Graphs for SPD-GNN training and for the candidate addresses (output: data/graphs/sp_graphs/<case>.pt)
python -m laundernet.cli build-sp-graphs --all-cases
```
`graphx.yaml` uses **`max_depth: 1`** for the RQ1 experiment (`original_max_depth: 15` is the thesis methodology and is *not* used). Hop semantics: the seed is hop 0, and addresses at hop ≤ max_depth are expanded, so with 1 nodes reach hop 2. `results/<run>/graph/<case>/graphx_stats.json → hops` records the depth actually reached (`max_expanded_hop`, `max_node_hop`).

The fan-out filter (`graphx.yaml: fanout_filter`) marks dust/airdrop leaves of batched transfers as `fanout_dust`. They stay in the EMDG as evidence but are not tracked or scored (list: `graphx_fanout_filtered.csv`).

## 15. SPD-GNN training
```bash
# Leave-one-case-out training: 7 folds, one checkpoint per held-out case
# (output: results/<run>/checkpoints/spd_gnn/fold_<case>.pt, training/split_manifest.json, spd_gnn_training.json)
python -m laundernet.cli train-spd-gnn

# Reload every fold checkpoint and recompute its test metrics from the split manifest
# (exit code 4 if any fold does not reproduce; output: training/spd_gnn_evaluation.json)
python -m laundernet.cli evaluate-spd-gnn

# Classify each case's candidates (300-2,000 transfers) with the fold model that never saw that case
python -m laundernet.cli predict-sp

# Re-run GraphX with the predictions fed back into isTrackable (the "updated GraphX" / EMDG)
python -m laundernet.cli build-graphx --all-cases --mode updated
```
Each epoch prints the epoch, training and validation loss, training and validation duration, GPU name and VRAM, average epoch time, elapsed time, estimated remaining time, estimated total time and early-stopping status. All of these are measured, not hard-coded. Labels are on the **root node only**. pos_weight = negatives/positives over training roots (floored at `min_pos_weight`). The decision threshold is tuned by F2 on **validation** roots. Test graphs are identified by **(case, root)**. `leakage` in the training JSON lists SP roots shared between cases.

## 16. Suspicion scoring
```bash
# Topological suspicion α (Eq. 1) + degree/clustering/density (output: results/detection/<case>/suspicion_topological.csv)
python -m laundernet.cli score-topological --all-cases

# Temporal suspicion β: Gini account score, TxSpike bursts, burst-weighted activity (Eqs. 2-4)
python -m laundernet.cli score-temporal --all-cases

# Monetary suspicion γ: 2-day transaction ratings, balance factor, KL divergence (Eq. 5)
python -m laundernet.cli score-monetary --all-cases

# Integrated score f (Eq. 6, b in suspicion.yaml) with ranking, subsets and distributions
python -m laundernet.cli integrate-scores --all-cases
```
Here S is the heist set (GraphX ML addresses). Every row of `suspicion_scores.csv` lists the inputs behind its scores.

## 17. Dense subgraph detection
```bash
# Algorithm 2: greedy peeling with a weighted priority tree (output: dense_subgraph.json, dense_subgraph_nodes.csv)
python -m laundernet.cli detect-dense-subgraph --all-cases
```
The dense subgraph is a **ranking** (`dense_ranking.csv`). It never replaces the GraphX set. `dense_subgraph.json → diagnostics` must show `range_violations: 0`. Set `suspicion.yaml: strict: true` to make any violation an error.

## 18. Maximum-flow tracing
```bash
# Algorithm 3 max flow + Algorithm 5 bounded backward search (1 layer). Final set = GraphX ∪ path-added
# (output: laundernet_final.json, address_provenance.csv, stage_sets.json, backward_search_paths.csv)
python -m laundernet.cli trace-max-flow --all-cases
```

## 19. Baseline experiments
```bash
# Complete LaunderNet pipeline (initial GraphX, SP-Graphs, LOCO SPD-GNN, the no-SPD-GNN ablation, updated GraphX,
# scoring, dense ranking, max flow + backward search)
python -m laundernet.cli run-laundernet --all-cases

# UMDG (no SPD-GNN) and ETTracker (UMDG + SPD-GNN) baselines
python -m laundernet.cli run-ettracker --all-cases

# DenseFlow and DenseFlow+ on the same normalized data (output: results/detection/<case>/denseflow*_result.json)
python -m laundernet.cli run-baselines --all-cases
```
DenseFlow uses MultiBurst without score weighting. DenseFlow+ uses TxSpike (DenseFlow+ Alg. 1) with Gini score weighting. Each writes `*_execution_log.json` proving which path ran. Baseline adaptations are in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md). Baselines are not tuned in LaunderNet's favour.

## 20. Evaluation metrics
```bash
# Precision, Recall, F1, MCR and Expansion Rate for every case and method, plus the α/β/γ ablation
python -m laundernet.cli compare --all-cases

# Aggregate the 11 cases (incl. large/small classes) into CSV/JSON and draw all figures
python -m laundernet.cli report --all-cases
```
```bash
# HarvestFinance fan-out filter: off vs. the grid in graphx.yaml (output: fanout_sensitivity.csv)
python -m laundernet.cli fanout-sensitivity --case HarvestFinance

# Ground-truth audit: Reference A vs Reference B, invalid/duplicate/missing-from-input addresses
python -m laundernet.cli gt-audit --all-cases

# Consolidated RQ1 report (7 methods, macro/micro averages, stage evaluation) -> reports/rq1_experimental_evaluation.md
python -m laundernet.cli report-rq1 --all-cases
```
* **Universe U** = all addresses of the normalised transfers (EOA + internal + token) + seeds. P ⊆ U and TP ≤ |G ∩ U| are asserted.
  `recall_end_to_end = TP/|G|`, `recall_available = TP/|G ∩ U|`, `FN = fn_missing_data + fn_algorithm`. A zero denominator gives null, never 1.
* **MCR** = `min(A_unique, A_seed, A_stolen) / A_stolen`. A_unique is the max flow from the seeds into the detected set, so each ETH is counted once. It is **N/A unless `cases.yaml: stolen_amount_eth`** is filled in from a cited source. `mcr_seed_scope = A_unique / A_seed` is a secondary measure (near 1 for any method that keeps the seed's direct recipients).
* **Expansion Rate**: `expansion_rate_unverified = |ours ∖ ETTracker| / |ETTracker|`. `expansion_rate_verified` counts only additions found in **Reference B** (`data/labels/<case>/verified_independent.csv` with columns `address,source,evidence,verified_by`). It is N/A without that file. Overlap with Reference A is shown separately and is never called verified.

**Ground-truth caveat:** Reference A is ETTracker's published ML set, which favours the ETTracker baseline. Ground-truth files are never modified by the pipeline.

## 21. Result locations
Raw data, the request cache, normalised transfers and labels are **shared inputs** (`data/`). Every derived output of a run goes to `results/<run>/` (default `corrected/run_001`, set by `experiment.yaml: default_run` or `--run`). Earlier experiments are never overwritten.

| Path | Content |
|---|---|
| `data/raw/<case>/`, `data/processed/<case>/` | crawl, crawl report, normalised transfers (shared, reused by every run) |
| `results/<run>/config_snapshot/` | the YAML configs used by the run |
| `results/<run>/graphs/{umdg,ettracker,graphx_initial,graphx_nospd,graphx,sp_graphs}/` | graphs |
| `results/<run>/graph/<case>/` | graph statistics, hops reached, fan-out filter list |
| `results/<run>/training/`, `results/<run>/checkpoints/spd_gnn/` | split manifest, LOCO folds, evaluation, predictions, fold checkpoints |
| `results/<run>/detection/{graphx,graphx_nospd}/<case>/` | scores, dense ranking, flow, backward search, provenance, final output |
| `results/<run>/detection/baselines/<case>/` | DenseFlow / DenseFlow+ results and execution logs |
| `results/<run>/evaluation/<case>/` | `evaluation.csv/json`, `stage_evaluation.csv`, `ground_truth_audit.json`, `ablation.csv` |
| `results/<run>/reports/` | `rq1_all_cases.csv`, `rq1_macro_micro.csv`, `rq1_experimental_evaluation.md` |
| `results/baseline/<name>/` | imported earlier experiment (read-only) |
| `reports/` | `implementation_audit.md`, latest `rq1_experimental_evaluation.md` |

## 22. Troubleshooting
| Symptom | Fix |
|---|---|
| `Invalid or missing Etherscan API key` / status FAILED | Put the key in `.env` (section 10) |
| status INCOMPLETE with "daily request budget reached" | Wait for the quota reset, then run `fetch --resume` |
| status INCOMPLETE with `unsplittable_blocks` | One block holds ≥ 10,000 transfers for one address; the free API cannot page it. The report lists the address and block; the limitation must be reported |
| `transfers.csv.gz missing` | Run `normalize` first |
| `sp_dataset.csv.gz not found` warning | Run `fetch-references` then `build-sp-dataset` (also makes crawling cheaper) |
| `Need SP-Graphs of both classes to train` | Not enough labeled SPs in the GraphX graphs (e.g. a single small case); train on `--all-cases` |
| CUDA not used | `check-environment`; reinstall PyTorch with the cu124 index URL |
| Checking an installation without an API key | `python scripts/run_synthetic_demo.py --root /tmp/demo` runs every stage on **synthetic** data (needs a new/empty folder; not experimental results) |
| `graph has no edges in run ...` | The run directory is stale or empty: rebuild with `build-graphx --case <case>` or use a new `--run` |
| `evaluate-spd-gnn` exits 4 | A fold checkpoint did not reproduce its metrics; retrain with `train-spd-gnn` |
| `import-baseline`: already exists | Baselines are never overwritten; choose another `--name` |

## 23. Reproducibility instructions
Complete end-to-end procedure, in order:
```bash
# 1. Install and prepare references, SP labels, seeds and ground truth
bash scripts/setup.sh

# 2. Add the free Etherscan API key to .env (see section 10)
nano .env

# 3. Fetch all 11 cases (rerun this line to resume after an interruption) and validate completeness
bash scripts/fetch_all.sh

# 4. Run LaunderNet, ETTracker, DenseFlow and DenseFlow+ on the shared data
bash scripts/run_all.sh

# 5. Evaluate (metrics, ablation, stage evaluation) and produce the RQ1 report and figures
bash scripts/evaluate_all.sh
```

**Corrected run on data you already crawled** (no recrawl, no new API calls):
```bash
# Keep the earlier experiment as the "before" side of the comparison (copied, never modified)
python -m laundernet.cli import-baseline --source "result max depth 1.zip" --name original_experiment

# Diagnose the earlier experiment from its own files (-> reports/baseline_audit.md and baseline_audit.json)
python -m laundernet.cli audit-baseline --baseline original_experiment

# Run LaunderNet, the ablation and all baselines into results/corrected/run_001/
bash scripts/run_all.sh

# Metrics per case and method
python -m laundernet.cli compare --all-cases

# RQ1 report with before-vs-after tables
python -m laundernet.cli report-rq1 --all-cases --baseline original_experiment
```
What was corrected and why: [reports/implementation_audit.md](reports/implementation_audit.md). The earlier experiment's diagnostics are in [reports/baseline_audit.md](reports/baseline_audit.md).

Before you run it:
* **Configs:** take the new `configs/` but keep your own edits to `cases.yaml` (for example `end_block`). The new keys `stolen_amount_eth` / `stolen_amount_source` stay `null` until you fill them in from a cited source.
* **Depth:** the earlier run had `graphx.yaml: max_depth: 2` with `crawler.yaml: max_depth: 1`. Its counters show GraphX expanded only hops 0–1, because hop-2 addresses had no crawled history. The corrected `max_depth: 1` expands the same addresses. Keep `crawler.yaml: max_depth: 1`.
* **Runtime:** SPD-GNN now trains 7 leave-one-case-out folds (the earlier single model took about 400 s on the RTX 4090, so expect several times that).
The same steps exist as Python entry points: `experiments/run_laundernet.py`, `run_ettracker.py`, `run_denseflow.py`, `run_comparison.py` (each accepts `--case NAME`).

Determinism, the recorded environment and the verification status are described in [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md). Reference-material analysis and every interpretation decision are in [docs/REFERENCE_ANALYSIS.md](docs/REFERENCE_ANALYSIS.md).
