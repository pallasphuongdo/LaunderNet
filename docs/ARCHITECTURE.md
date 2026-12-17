# Architecture

```
Etherscan free API (V2)                 ETTracker repo (pinned commit, downloaded)
        │  data/etherscan_client.py              │ SP-Dataset.zip, TrackResult/*.gml
        ▼  data/pagination.py, crawler.py        ▼ data/reference.py
data/raw/{case}/  address/*.json.gz, hash/*.json.gz, checkpoint.json, crawl_report.json
        │  data/validator.py  (COMPLETE | INCOMPLETE | FAILED)
        ▼  data/normalizer.py
data/processed/{case}/transfers.csv.gz  ◀── ONE shared table (EOA + INTERNAL + TOKEN)
        │                       │
        │ graph/umdg.py          │ graph/graphx.py ── sp/ (Formula 3, SP-Graph, SPD-GNN) ──┐
        ▼ (ETTracker baseline)   ▼ (initial)                                               │ feedback
data/graphs/umdg/{case}     data/graphs/graphx_initial/{case} ──► predictions ──► graphx (updated) = EMDG
                                                                                   │
                          scoring/ (α, β, γ, f, g)  ◄──────────────────────────────┘
                                   │
                          detection/dense_subgraph.py (Alg. 2) → detection/max_flow.py (Alg. 3)
                                   │
baselines/denseflow.py, denseflow_plus.py (same transfers table)
                                   │
evaluation/ (P, R, F1, MCR, expansion, ablation, reporting) → results/
```

**Separation of responsibilities.** Fetching (`data/crawler.py`) never builds tracking graphs. Normalization never fetches. Graph builders never call the API: they read only `data/processed/`. Both frameworks consume the same `transfers.csv.gz`.

**Why the crawler knows about leaf/middle recipients.** The crawl horizon must contain every address that either tracker can follow. Both papers use the same leaf/middle rule, so the crawler applies it to choose its frontier. That frontier is the union of what UMDG and GraphX need, and data are fetched once.

**Orchestration.** `pipeline.py` holds one function per CLI stage, and `cli.py` exposes them. `experiments/*.py` and `scripts/*.sh` are thin wrappers that run the same CLI commands in order.

**Storage.** Everything is plain files: gzip JSON for raw data, CSV for tables and graphs, JSON for reports, and a `.pt` file for SP-Graphs and the model. There are no databases or services.
