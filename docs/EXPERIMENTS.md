# Experiments (RQ1)

All experiments run on the same normalized Etherscan dataset of the seven cases. Commands are in the README; outputs are below. No result is precomputed or shipped: everything under `results/` is produced on your machine.

| Exp. | Question | Command(s) | Main outputs |
|---|---|---|---|
| A — Fund flow reconstruction | ETTracker UMDG vs LaunderNet GraphX/EMDG | `run-ettracker`, `run-laundernet` | `results/graph/{case}/umdg_stats.json`, `graphx_initial_stats.json`, `graphx_stats.json`, `emdg_stats.json`; rows `ETTracker` / `LaunderNet-GraphX` in `evaluation.csv` |
| B — SP detection | SPD-GNN quality | `train-spd-gnn`, `evaluate-spd-gnn`, `predict-sp` | `results/training/spd_gnn_training.json` (history, precision/recall/F1, confusion matrix, train/inference time, device, VRAM), `spd_gnn_evaluation.json` (threshold sweep), `predictions/{case}.csv` |
| C — Suspicion scoring | contribution of α, β, γ and their fusion | `score-*`, `integrate-scores`, `compare` | `results/detection/{case}/suspicion_*.csv/json`; `results/evaluation/{case}/ablation.csv` (all 7 dimension subsets) |
| D — Dense subgraph | S*, density, flows, paths, time | `detect-dense-subgraph`, `trace-max-flow` | `dense_subgraph.json`, `dense_subgraph_nodes.csv`, `dense_trajectory.csv`, `max_flow.json`, `laundering_paths.json`, `laundernet_final.json` |
| E — Complete evaluation | LaunderNet vs ETTracker, DenseFlow, DenseFlow+ | `run-baselines`, `compare`, `report` | `results/evaluation/all_cases_evaluation.csv`, `summary_by_method.csv`, `summary_by_size_class.csv`, `all_cases_summary.json`, figures |

## Metrics per method and case (`evaluation.csv`)
`precision, recall, f1, mcr, mcr_uncapped, expansion_rate_vs_ETTracker, coverage_vs_ETTracker, additional_verified/unverified, ml_addresses, ml_transactions, sp_addresses, labeled_sp, estimated_illicit_flow_eth, ground_truth_source`.

* **ML transactions:** the transfer records in the method's graph whose sender is in the method's detected ML set.
* **SP addresses:** reported as N/A for DenseFlow and DenseFlow+, which are not SP-aware.

## Timing and resources
* `results/evaluation/{case}/timings.json`: wall time and peak Python heap for each stage (crawl, normalize, tracking, SP-Graph construction, scoring, dense subgraph, max flow, baselines), plus the process's peak RSS.
* `crawl_report.json`: crawl duration per session.
* `spd_gnn_training.json`: epoch times, total training time and peak VRAM.

## Baseline adaptations (documented, not tuned)
* **ETTracker:** UMDG with the heuristic `T_a > 1000` (paper RQ1 setting "w/o SPD-GNN"). With `umdg.yaml: use_spd_gnn: true` it uses the same SPD-GNN predictions instead. Its horizon is bounded by the shared crawl.
* **DenseFlow / DenseFlow+:** Re-implemented from the published equations, because the reference repository depends on spartan2 notebooks with hard-coded paths. They take as input the case's downstream EOA + internal ETH network (their papers used XBlockFlow ETH transaction data). The suspicion metric differs between the two only in the Gini weighting of β (see ALGORITHMS.md). Max flow is identical to LaunderNet's Algorithm 3. Their M is not filtered by SP roles.
* **Hyper-parameters:** b = 32, the 2-day rating window, monthly slices and multiburst bound 0.5 are identical for all three dense methods.

## Figures (`results/figures/`)
| # | File | Content |
|---|---|---|
| 01 | `{case}/01_graphx_fund_flow.png` | GraphX fund-flow network |
| 02 | `{case}/02_emdg_transaction_graph.png` | EMDG transaction graph (edges by transfer type) |
| 03 | `{case}/03_umdg_baseline.png` | UMDG baseline graph |
| 04 | `04_sp_distribution.png` | Service Provider distribution |
| 05 | `05_spd_gnn_training_curves.png` | SPD-GNN training and validation curves |
| 06 | `06_spd_gnn_confusion_matrix.png` | Confusion matrix |
| 07–10 | `{case}/07…10_*_distribution.png` | Topological, temporal, monetary and integrated score distributions |
| 11 | `{case}/11_dense_subgraph.png` | Dense suspicious subgraph |
| 12 | `{case}/12_max_flow_paths.png` | Maximum-flow laundering paths |
| 13 | `13_performance_{precision,recall,f1,mcr}.png` | Performance across the seven cases |

Graph figures with more than 300 nodes are drawn from a sample of seeds plus the highest-degree nodes; the title says so. Sampling affects the drawing only, never the detection pipeline.

## Corrected RQ1 experiment set
| Method | What it is |
|---|---|
| ETTracker | UMDG + SPD-GNN feedback (baseline) |
| UMDG | ETTracker tracking without SPD-GNN |
| GraphX | LaunderNet tracking (Alg. 1) + EMDG, with SPD-GNN feedback |
| LaunderNet − SPD-GNN | GraphX without SP detection, then the same downstream stages (ablation) |
| LaunderNet | GraphX ∪ max-flow/backward-search additions (final output) |
| DenseFlow / DenseFlow+ | MultiBurst / TxSpike + Gini weighting on the same normalised data |

All methods are reported per case, with macro averages (N/A excluded and counted) and micro averages.
Stages (GraphX, dense ranking top set, final) are evaluated separately in `stage_evaluation.csv`.
The fan-out sensitivity grid is analysis only: the reported run uses the configured filter.
Runtime: UMDG vs GraphX wall time per stage in `timings.json`.
