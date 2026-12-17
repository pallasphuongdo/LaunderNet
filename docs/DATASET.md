# Dataset

## Seven fixed cases
AscendEXHacker, BitmartHack, CreamFinance, EasyfiHacker, HarvestFinance, NexusMutualHacker, VulcanForged.
`configs/cases.yaml` is validated on every run. Adding, removing or duplicating a case raises `CaseConfigError`, and so does an invalid seed.

| Case | Seed (derived) | First outgoing transfer (UTC) |
|---|---|---|
| AscendEXHacker | 0x2c6900b24221de2b4a45c8c89482fff96ffb7e55 | 2021-12-11 21:58:43 |
| BitmartHack | 0x39fb0dcd13945b835d47410ae0de7181d3edf270 | 2021-12-04 22:29:46 |
| CreamFinance | 0xce1f4b4f17224ec6df16eeb1e3e5321c54ff6ede | 2021-06-21 16:25:51 |
| EasyfiHacker | 0x83a2eb63b6cc296529468afa85dbde4a469d8b37 | 2021-04-19 10:36:56 |
| HarvestFinance | 0xf224ab004461540778a914ea397c589b677e27bb | 2020-10-26 02:53:58 |
| NexusMutualHacker | 0x09923e35f19687a524bbca7d42b92b6748534f25 | 2020-12-14 22:42:54 |
| VulcanForged | 0x48ad05a3b73c9e7fac5918857687d6a11d2c73b1 | 2021-12-13 00:44:15 |

Each seed is the sender of the chronologically first edge, in the published ETTracker TrackResult graph, whose sender is ML and not SP. `derive-seeds --all-cases` reproduces and checks this; all seven match.

## Blockchain data — Etherscan only
| Endpoint (free tier) | Used for |
|---|---|
| `account/txlist`, `txlistinternal`, `tokentx` (by address) | address histories (EOA / internal ETH / ERC-20) |
| `account/txlistinternal&txhash=` | all internal transfers of one hash |
| `proxy/eth_getTransactionReceipt` | ERC-20 `Transfer` logs of one hash (no token-by-hash endpoint exists) |
| `proxy/eth_call` decimals() / symbol() | token metadata when `tokentx` did not supply it |
| `proxy/eth_getCode` | is-contract feature (F30) |
| `block/getblocknobytime`, `proxy/eth_blockNumber` | start block b0 and frozen end block |

No other blockchain provider, explorer, Dune or XBlock API is contacted. Name tags (`nametag/getaddresstag`) are PRO+ only and are not used.

## Crawl plan and completeness
See `data/crawler.py` and `data/validator.py`:
* Depth 0 (seeds): full history from b0, using block-range cursoring under the 10,000-record window.
* Depth ≥ 1: an all-time probe of 2,001 records per type. ≤ 2,000 records means the history is complete; more means a high-activity, probe-only address (ETTracker omits addresses with more than 2,000 transfers).
* Hash enrichment for every qualifying outgoing transfer.
* Frontier: leaf and middle recipients that are not labeled SPs, up to `crawl.max_depth` (your setting: 1). With 1, hop-2 nodes have no activity counts. GraphX stays at depth 1 either way; crawling at 2 is only a data superset.
* Status rules are in the validator docstring. A case is never labeled COMPLETE while any request group failed, any full-history pagination is unverified (including unsplittable blocks), the frontier is not exhausted, or any record lacks its hash, block or timestamp.

**Request budget (to plan the free-tier quota).** Requests ≈ 3 × (addresses crawled) + extra pages for seeds + 2 × (qualifying outgoing hashes) + (contract-flag lookups) + 2 × (unknown tokens). At 2.8 req/s, 100,000 requests take about 10 h. The crawler stops cleanly at `daily_request_budget` and resumes with `fetch --resume`. Real sizes are not known before crawling, so the ETA shown during crawling covers the currently known workload, which grows as the frontier expands.

## Normalized schema
`data/processed/{case}/transfers.csv.gz` has the columns `record_id, tx_hash, block_number, timestamp, tx_type, from, to, value_raw, value, asset, token_symbol, token_decimals, is_error, gas, gas_price, gas_used, trace_id, log_index, source`. Deduplication rules are in `data/normalizer.py`. Failed transfers are kept, flagged `is_error = 1`, and excluded by every algorithm.

## SP labels (Formula 3)
`build-sp-dataset` writes `data/labels/sp_dataset.csv.gz` and `sp_dataset_report.json`. With no per-source files, every label comes from the published ETTracker SP-Dataset (provenance `ettracker_sp_dataset`), which ETTracker's authors already fused with Formula 3. Verified counts match ETTracker Table 1:

| Category | Addresses |
|---|---|
| CEX | 1,815 |
| DEX | 196,584 |
| CrossChain | 2,513 |
| Token | 360,683 |
| Mixer | 140 |
| NFT | 89,757 |
| Others | 573,088 |
| **SP total** | **1,224,580** |
| Unknown + Hacker | 654,130 (non-SP) |

**Limitation:** the original per-source records are not public, so the three-source fusion is not re-executed for those addresses. Formula 3 is applied to any per-source CSVs you place in `data/labels/sources/`.

## Ground truth
By default, `data/labels/{case}/ground_truth.csv` holds the published ETTracker ML addresses (MLAddress = 1 and SPAddress ≠ 1). ML counts per case: AscendEX 74, Bitmart 6, Cream 35, Easyfi 1,858, Harvest 27, Nexus 10, Vulcan 28. This mirrors ETTracker's own practice of using XBlockFlow output as pseudo-ground truth. Because it is ETTracker's output, comparisons favour the ETTracker baseline; every evaluation file states the ground-truth source. To use other labels (e.g. XBlockFlow), put `data/labels/{case}/ground_truth_user.csv` (columns `address,label`, with `label=ml`) in place; it takes precedence.

## Large vs small cases
Size classes are not fixed in advance. `report` assigns **large** to a case whose normalized transfer count is ≥ the median of the seven cases and **small** otherwise, using the measured counts in `normalize_report.json`. The classes and counts are written to `results/evaluation/all_cases_summary.json`.

## Labels: Reference A and Reference B
* **Reference A** — `data/labels/<case>/ground_truth.csv`: ETTracker's published ML addresses (pseudo-ground-truth; favours ETTracker).
* **Reference B** — `data/labels/<case>/verified_independent.csv` (optional): addresses verified independently of every tracker.
  Required columns: `address,source,evidence,verified_by`. Only Reference B can make an expansion "verified".
* Addresses are normalised (lower-case, `0x` + 40 hex). `gt-audit` reports invalid entries, duplicates, coverage of the input data and the A/B overlap. The pipeline never edits label files.
* `cases.yaml: stolen_amount_eth` / `stolen_amount_source` — fill in from a cited incident report to enable MCR; leave `null` otherwise.
