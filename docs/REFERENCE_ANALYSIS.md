# Reference Analysis (Phase 1)

This document records what was read before implementation, what was reused, what had to be
adapted, and every interpretation decision. The thesis (`my kaitibaogao.docx`, Research Point 1)
is the authoritative specification; when sources disagree the thesis wins, and any deviation is
listed in Section 9.

Sources inspected:

| # | Source | Role |
|---|--------|------|
| T | Thesis proposal, RP1 SP1–SP3, Algorithms 1–3, Eqs. (1)–(7), experimental design (RQ1) | Specification |
| P1 | Wu et al., *ETTracker: A fund tracking framework for anti-money laundering on Ethereum*, ESWA 296 (2026) 128900 | UMDG, Formula 3, SP-Dataset, SP-Graph, SPD-GNN, metrics |
| P2 | Lin et al., *DenseFlow: Spotting Cryptocurrency Money Laundering in Ethereum Transaction Graphs*, WWW'24 | DenseFlow baseline |
| P3 | Wu et al., *From Shadows to Light: Uncovering Money Laundering in Ethereum Transaction Graphs* (DenseFlow+, SSRN preprint) | DenseFlow+ baseline; source of thesis SP2/SP3 equations |
| P4 | Liu, Hooi, Faloutsos, *HoloScope: Topology-and-Spike Aware Fraud Detection*, CIKM'17 | Origin of contrast suspiciousness, MultiBurst, exponential fusion |
| R1 | github.com/fduwch/ETTracker | SP-Dataset, TrackResult graphs, SPD-GNN training code |
| R2 | github.com/DenseFlow/DenseFlow_Tool | DenseFlow reference code (spartan2/HoloScope based), max-flow, metric code |
| R3 | github.com/DenseFlow/EthHeist | Inspected; contains only two figures (`xblockflow.png`, `ml_model.png`) and a 1-byte `pic` file — no data or code |

---

## 1. Repository architecture

### R1 — ETTracker
```
README.md                 (empty: "# ETTracker")
SP-Dataset.zip            -> SP-Dataset.json, 124 MB, 15 categories, 1,878,711 address entries
TrackResult/*.gml         published ETTracker fund-flow graphs for 11 cases (incl. our 7)
SPD-GNN/model.py          a SAGEConv('pool') node classifier named "GCN"
SPD-GNN/train.py          DGL training loop, weighted CE, focal-loss variant, threshold search
```
* **No license file.** LaunderNet therefore does *not* redistribute R1 files; `python -m laundernet.cli fetch-references` downloads them from GitHub on the user's machine.
* `SP-Dataset.json` is a dict `{category: [{address: name}, ...]}`. Category sizes:
  Unknown 653,291; Token 351,390; DeFi 307,003; Wallet 195,730; DEX 196,585; NFT 89,757; dApp 26,678; Stake 19,888;
  Sevice (sic) 19,325; StableCoin 9,293; Tool 4,464; CrossChain 2,513; CEX 1,815; Hacker 839; Mixer 140.
  These reproduce Table 1 of P1 exactly: Token 360,683 = Token+StableCoin; Others 573,088 = DeFi+Wallet+dApp+Stake+Sevice+Tool.
* The dataset is **already fused** (one label per address). The per-source (Etherscan / XBlock / Dune) records that Formula 3 consumes are not published.
* `TrackResult/{case}.gml`: directed multigraph. Node attributes: `address, MLAddress, SPAddress, KSPAddress (known SP), LMLAddress (leaf ML), OSPAddress (terminal SP), HSPAddress (>1000-tx heuristic SP), USPAddress, DSPAddress, SMLAddress, PMAddress, TGTAddress, MXAddress`. Edge attributes: `timestamp, Token, value, hash, umdg_id`.
  Counting nodes with `MLAddress=1 ∧ SPAddress≠1` reproduces the ML_A column of P1 Table 5 (Bitmart 6, Cream 35, Easyfi 1858, Harvest 27, Nexus 10, Vulcan 28).

### R2 — DenseFlow_Tool
```
Code/Datatran_1.py, holodatatran.py, Cubedatatran.py   CSV -> spartan tensors
Code/myHoloscope.py        runs spartan2 HoloScope at levels 0..6, writes heist sets to xlsx
Code/myMaxflow.py          OR-Tools SimpleMaxFlow from source to each heist node
Code/Check.py              precision / recall / MCR evaluation
spartan2-master/           vendored spartan2 incl. HoloScope (holoscopeFraudDect.py, edgepropertyAnalysis.py)
inputData/AML/{PlusTokenPonzi,AlphaHomora,CryptopiaHacker,UpbitHack}/  datasets (not our cases)
```
Hard-coded Windows paths (`F:/Inpluslab2023/...`), Python 3.7 bytecode, pandas `ExcelWriter.save()` (removed in pandas 2). It is a research
notebook pipeline, not a library; we re-implement the published equations instead of importing it.

### R3 — EthHeist
Contains only an XBlockFlow framework figure. The XBlockFlow labels that P1 used as pseudo-ground truth are **not** published there.

---

## 2. Relevant source files and reusable logic

| Need | Reference location | What we reuse |
|------|--------------------|---------------|
| UMDG tracking | P1 Alg. 1, §3.1 | queue of `(α, b)`, hash aggregation, leaf/middle recipients, `isTrackable`, `|inflow(Q)|` cap |
| Formula 3 | P1 Eq. (3) (= the image supplied by the user) | implemented verbatim (Section 6) |
| SP categories | P1 Table 1 + SP-Dataset keys | category → {CEX, DEX, CrossChain, Token, Mixer, NFT, Others}; Unknown/Hacker are non-SP |
| Terminal SPs | P1 §3.1, thesis SP1 | Mixer, CrossChain, CEX never propagate taint |
| isTrackable thresholds | P1 §4.3 | `<300` txs → ML candidate; `300–2000` → SPD-GNN; `>2000` → omitted (graph-explosion guard); w/o SPD-GNN: `>1000` → unlabeled SP |
| SP-Graph | P1 Alg. 2 | backward BFS, depth increments only at ML nodes, induced subgraph |
| SPD-GNN | P1 Table 3, Eq. (4)–(5) | exact layer sizes, AdamW, cosine warm restarts, pos_weight, recall term α=0.7, n=2 |
| Node features | P1 Table 2 | F0–F30 (31 features) |
| Burst detection | R2 `edgepropertyAnalysis.awakburstpoints_recur/recurFindAwakePt` | MultiBurst awakening/peak recursion, multiburst bound 0.5 |
| KL + balance | R2 `suspratedivergence` | +1 multinomial prior, `bal=min(s/o, o/s)` on smoothed counts, max-normalisation |
| Exponential fusion | R2 `qfunc(scale='exp')`, `b=32` default | `b^(Σ−3)` |
| Max-flow | R2 `myMaxflow.py` | OR-Tools SimpleMaxFlow, transaction amounts as capacities, flow nodes `F`, `M=S*∪F` |
| MCR | R2 `Check.check_metrics` | `min(Σ value sent by M_pred / Σ value sent by M_true, 1)` |

---

## 3. GraphX vs. UMDG (what actually differs)

Both follow the same skeleton (P1 Alg. 1 ≈ thesis Alg. 1). Differences mandated by the thesis:

| Aspect | UMDG (ETTracker baseline) | GraphX (LaunderNet, thesis Alg. 1) |
|--------|---------------------------|-------------------------------------|
| Queue element | `(α, b)` | `(α, b, depth)` with `depth > max_depth → skip` (thesis: ≤15; experiment: 1) |
| Small-tx filter | 0.01 ETH / $10 stablecoin (P1 step 1) | 0.01 ETH (Alg. 1 line 8) + documented token policy |
| Trackability | `isTrackable(α')` | `isTrackable(α', address_cache)` with memoisation |
| Unlabeled SP handling | heuristic `T_a>1000` (w/o SPD-GNN, P1 RQ1 setting) | SPD-GNN prediction fed back into an *updated* GraphX pass |
| Output | `G_flow` | `G_flow` → **EMDG**: node roles (original / intermediate / known SP / predicted SP / terminal SP / leaf) + SP categories, edge types preserved |
| Downstream | stops at tracking | feeds SP2 suspicion scoring and SP3 dense subgraph + max-flow |
| Termination | queue empty or `|inflow(Q)| ≥ Ψ` | queue empty or addresses that ever entered `Q` ≥ 100,000 (thesis text) |

Implementation consequence: `graph/umdg.py` and `graph/graphx.py` share the hash-aggregation and
leaf/middle code (`graph/graph_utils.py`) but are separate trackers with separate configs and outputs.
UMDG never sees SPD-GNN predictions in the default (paper RQ1) setting; `--with-spd-gnn` reproduces "full ETTracker".

Thesis Algorithm 1 reuses the symbols Ω and Ψ for several things (address set, per-address transaction
set, SP label set, processed-hash set, termination threshold). We disambiguate them as
`Ω_seed` (initial ML addresses), `Ω_α` (transactions of α after b), `Ψ_label` (SP labels),
`Ψ_hash` (processed hashes), `Ψ_addr` (addresses already enqueued) and `Q_max=100,000`.

---

## 4. SPD-GNN implementation requirements

* **Architecture (P1 Table 3)**: Linear 31→64 + ReLU + Dropout 0.3 → 2 × GATConv (64→64 = 16×4 heads, dropout 0.3), each followed by BatchNorm(momentum 0.1) + ELU with skip connections → GATConv(64→32, 1 head) → Linear 32→2 (Kaiming init).
* **Loss**: weighted CE (Eq. 4) with `w1/w0 = n_neg/n_pos` + recall term `α Σ y_i (1−ŷ_i)²` (Eq. 5), α = 0.7.
* **Optimiser**: AdamW (lr 1e-3, wd 5e-4), CosineAnnealingWarmRestarts(T0=10, T_mult=2), grad-clip 1.0.
* **Task**: node classification of the SP-Graph root (SP vs non-SP). The released R1 code trains node-level labels on all nodes of each SP-Graph; we train on all labelled nodes and report metrics on roots and on all nodes.
* **Framework**: R1 uses DGL. DGL publishes no wheels for PyTorch ≥ 2.5, which complicates a clean RTX 4090 install, so we use **PyTorch Geometric `GATConv`** (pure Python on top of PyTorch). The layer semantics are equivalent; justified in `docs/REPRODUCIBILITY.md`.
* Note: the R1 `model.py` actually contains a SAGEConv network, not the GAT of Table 3. We follow the paper/thesis (GAT).

---

## 5. DenseFlow / DenseFlow+ algorithms

| Component | DenseFlow (P2) | DenseFlow+ (P3) = thesis SP2/SP3 |
|-----------|----------------|-----------------------------------|
| α (topology) | Eq. 1: `Σ_{j∈S} e_ji / Σ_{k∈V} e_ki` | same |
| β (temporal) | Eq. 2–3: Φ = Σ_(o,p) k_op·Δa_op · Σ_{t∈T_S^i} I(t∈[t_o,t_p]) (MultiBurst) | Eq. 6–7: Φ additionally weighted by the Gini-type account score `SCORE(i)_{T^k}`; TxSpike detection on amounts |
| γ (monetary) | Eq. 4–6: rating `R=A([t−d,t+d])/A(τ(t))`, month slices, `bal·KL` | Eq. 8–12: same, d = 2 days |
| Fusion | Eq. 7: `f_i(S)=Σ_{j∈S} e_ji·b^{α+β+γ−3}`; `g(S)=Σf/|S|` | Eq. 13–14 identical |
| Search | Alg. 1 greedy peeling with min priority tree | Alg. 2 lines 1–10 |
| Flow | OR-Tools max-flow, `M=S*∪F` | Alg. 2 lines 11–17 (= thesis Alg. 3) |
| Data | XBlockFlow-collected ETH transactions, "Heist" labels from taint analysis | same + LiquidExchange |

**Key observation:** thesis SP2/SP3 equations (1)–(7) and Algorithms 2–3 are those of DenseFlow+.
LaunderNet's methodological novelty in RQ1 is therefore the *input*: the suspicion search and flow
tracing operate on the GraphX/EMDG network (multi-type transfers, SP-aware termination, SPD-GNN feedback)
instead of an XBlockFlow taint-analysis dataset, and heist labels come from GraphX. The DenseFlow and
DenseFlow+ baselines are run on the case's full crawled downstream ETH transaction network
(the analogue of their XBlockFlow input), so all three detectors share one normalized Etherscan dataset.

---

## 6. Formula 3 (label fusion)

Read from the ETTracker paper Eq. (3) (identical to the image supplied with the request):

```
           ⎧ L1(a),                       if L1(a) = L2(a) = L3(a)
  L(a) =   ⎨
           ⎩ L_{argmax_{i∈{1,2,3}} P(S_i)}(a),   otherwise
```
`S1 = Etherscan, S2 = XBlock, S3 = Dune`, priority `P(S1) > P(S2) > P(S3)`.

*Inputs*: per-source label maps `L_i: address → category`. *Output*: one category per address.

*Interpretation*: read literally, `argmax_i P(S_i)` always selects S1. When S1 has no label for `a`
that literal reading would return "no label" even though S2/S3 have one, which contradicts the
paper's stated goal of comprehensive coverage. We therefore take the argmax **over the sources that
provide a label for a** (availability-aware). Whenever S1 has a label the two readings are
identical; the unit tests cover both branches and the strict reading is available as
`formula3(..., strict=True)`.

*What can actually be fused here*: Etherscan name tags are a PRO+ endpoint (not available on the free
API), XBlock and Dune must not be queried. LaunderNet therefore:
1. Applies Formula 3 to any per-source label files the user places in `data/labels/sources/{etherscan,xblock,dune}.csv` (e.g. exported legally by the user);
2. Uses the published ETTracker SP-Dataset (already fused with Formula 3 by its authors) for addresses with no per-source record, with provenance `ettracker_sp_dataset`;
3. Uses the free Etherscan API only to *enrich* (is-contract via `eth_getCode`, verified contract name via `getsourcecode`) — these are stored as metadata, never converted into SP categories.
The report `data/labels/sp_dataset_report.json` states exactly how many labels came from each path.
We do not claim to have rebuilt the original three-source dataset.

---

## 7. Findings from the PDFs used in the implementation

* **Seeds/ground truth (P1, R1)**: P1 evaluated on XBlockFlow output "as pseudo-ground truth". XBlockFlow labels are unavailable (R3 empty). We follow the same practice with the closest published labels: the ETTracker TrackResult ML set (`MLAddress=1 ∧ SPAddress≠1`). The seed of each case is derived reproducibly as the sender of the chronologically first edge whose sender is an ML, non-SP node (`derive-seeds` command). Derived seeds: AscendEX `0x2c6900b2…7e55`, Bitmart `0x39fb0dcd…f270`, Cream `0xce1f4b4f…6ede`, Easyfi `0x83a2eb63…8b37`, Harvest `0xf224ab00…27bb`, NexusMutual `0x09923e35…4f25`, VulcanForged `0x48ad05a3…73c9`.
  *Bias warning*: evaluating the ETTracker baseline against ETTracker's own published output favours it; reports flag this, and users can drop XBlockFlow labels into `data/labels/{case}/ground_truth.csv` to replace it.
* **MCR**: P3 prints `Σ_{(i,j):i∈M_pred} a_ij / Σ_{(i,k):k∈M_true} a_ik` (numerator by sender, denominator by recipient). R2 `Check.py` computes both sums by **sender** and caps at 1. The earlier implementation followed the code definition. Because loops are counted repeatedly, the corrected run replaces it with unique max-flow coverage: `min(A_unique, A_seed, A_stolen)/A_stolen` (see reports/implementation_audit.md §3).
* **Expansion rate (P1 Fig. 6b)**: "additional ML addresses beyond the baseline". Operational definition: `|M_LN \ M_base| / |M_base|`; we also report how many of the additional addresses are in ground truth.
* **HoloScope (P4)** explains the `b^(x−k)` fusion: it prevents a low value in one dimension from cancelling the others; b = 32 is the reference default.
* **Thresholds (P1)**: 0.01 ETH, $10 stablecoin, `T_a > 1000` heuristic, SPD-GNN candidates 300–2000 txs, back-traversal n = 2, recall α = 0.7, queue limit 100,000 (P1 §6).

---

## 8. Etherscan free-API facts that constrain the design

* V2 endpoint `https://api.etherscan.io/v2/api?chainid=1`, free tier 3 calls/s and 100,000 calls/day.
* `txlist`, `txlistinternal`, `tokentx`, `txlistinternal&txhash=`, `getblocknobytime`, `proxy eth_getTransactionReceipt`, `proxy eth_getCode`, `proxy eth_call`, `getsourcecode` are free.
* Name tags (`nametag/getaddresstag`) are PRO+ → no free label source from Etherscan.
* A single query returns at most a 10,000-record window (`page × offset ≤ 10000`). Completeness therefore needs block-range cursoring: re-query from the last returned block and deduplicate. If a single block holds ≥ 10,000 records for one address the window cannot be split further → recorded as INCOMPLETE.
* There is no token-transfers-by-hash endpoint. ERC-20 transfers inside a hash are recovered from the transaction receipt (`Transfer(address,address,uint256)` logs); decimals/symbol via `eth_call` when not already known from `tokentx`.

---

## 9. Implementation decisions and documented deviations

| # | Decision | Reason |
|---|----------|--------|
| D1 | Thesis Eq. (2) denominator printed as `dΣ j·a_j` → implemented `dΣ a_j` | printed form reduces to the constant `(1−d)/d`; P3 Eq. (5) has `Σ a_j` |
| D2 | `SCORE` uses time-ordered (not value-sorted) segments | thesis/P3 define it over the time series to capture late-phase concentration (Finding 3) |
| D3 | Amount-based dimensions (β, γ, max-flow capacity) use ETH-denominated transfers (EOA + internal); topology α and SP tracking use all transfer types | token amounts are not commensurable with ETH and historical prices are PRO-only on Etherscan |
| D4 | γ is max-normalised over V at S₀ (HoloScope `scale='max'`), β clipped to [0,1] | numerical safeguards; keep the exponent finite and incremental peeling exact |
| D5 | Rating `R` computed per receiving account (`rating_scope: account`) | per-node rating distributions as in HoloScope; `global` available in config |
| D6 | Formula 3 argmax over available sources | see Section 6 |
| D7 | Crawl depth for both trackers is the same configured `max_depth=1` | data are fetched once and shared; UMDG has no depth limit in P1, so the baseline is run with the same horizon (documented constraint) |
| D8 | Probe-then-crawl: non-seed addresses are fetched with a 2,001-record probe per type | ETTracker omits >2000-tx addresses; the probe both decides trackability and, for ≤2000 records, *is* the complete history |
| D9 | PyTorch Geometric instead of DGL | DGL has no wheels for current PyTorch/CUDA |
| D10 | Ground truth = ETTracker published ML set | XBlockFlow labels unavailable; flagged in every report |
| D11 | Max-flow on integer capacities (1 unit = 1e-9 ETH) | OR-Tools requires int64 capacities |
| D12 | Multiple seeds → super-source with unbounded arcs | Alg. 3 assumes one v0; single-seed cases are unaffected |
