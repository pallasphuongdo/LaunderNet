# Algorithms and Equations → Code

Each entry gives the thesis definition, the module that implements it, the test that checks it, and any interpretation. Deviation IDs (D1…D12) refer to `REFERENCE_ANALYSIS.md` §9.

## RP1 SP1 — EMDG fund-flow reconstruction

### Algorithm 1: GraphX fund tracking — `graph/graphx.py`
* Queue of `(α, b, depth)`; `depth > max_depth → skip`. The methodology value is 15 (`graphx.yaml: original_max_depth`). The RQ1 experiment uses **`max_depth: 1`** (seed = hop 0; hops 0–1 expanded; nodes reach hop 2).
* The 0.01 ETH filter applies to EOA and internal transfers only. Token transfers are never compared with an ETH threshold: stablecoins need ≥ 10 units (ETTracker's $10), and other tokens use `keep_positive` or `drop` (`TransferPolicy`).
* Hash aggregation: `TransferIndex.group(hash)` returns every EOA, internal and token transfer that shares the hash. Each one becomes its own edge (keyed by `record_id`), so types are never collapsed.
* Leaf and middle recipients: `graph_utils.recipient_patterns`. Values are compared per asset in raw integer units, and zero-value calls are ignored.
* `isTrackable(α', address_cache)`: `graph_builder.Trackability`, memoised. Rule order:
  1. labeled SP → stop;
  2. probe saturated or more than 2,000 transfers → omitted;
  3. fewer than 300 transfers → track;
  4. 300–2,000 transfers → the SPD-GNN decides, with the heuristic `>1000 = SP` as fallback;
  5. unknown → track.
* Termination: the queue empties, or 100,000 addresses have entered Q.
* Tests: `test_graphx.py`.

### Algorithm 1 of ETTracker: UMDG baseline — `graph/umdg.py`
Same skeleton without a depth field, with the heuristic isTrackable (RQ1 "w/o SPD-GNN" setting). Tests: `test_umdg.py`.

### EMDG — `graph/emdg.py`
Node roles: original / intermediate / leaf ML, known / predicted / heuristic SP, high-activity, and other. Each node also carries its SP category, a terminal-SP flag (terminal category, or an SP that received funds and sent none), and a laundering stage (placement / layering / integration). Tests: `test_emdg.py`.

### Formula 3 — `sp/formula3.py`, `sp/label_fusion.py`
`L(a) = L1(a)` if all three sources agree; otherwise the label of the highest-priority source, with Etherscan > XBlock > Dune. The argmax runs over the sources that have a label for `a` (D6); `strict=True` gives the literal reading. Tests: `test_formula3.py`.

### SP-Graph (ETTracker Alg. 2) — `sp/sp_graph.py`
Backward BFS whose depth increases only at ML predecessors (`d+1 if u is ML else d`), up to `n = 2`, with an induced subgraph and features F0–F30 (log1p). Tests: `test_sp_graph.py`.

### SPD-GNN — `sp/spd_gnn.py`
ETTracker Table 3 architecture. Loss = Eq. 4 weighted CE + α·mean[y(1−ŷ)²] (Eq. 5, α = 0.7). AdamW with cosine warm restarts, gradient clipping 1.0, and early stopping. `evaluate-spd-gnn` writes a threshold sweep (precision and recall vs threshold) to document the trade-off: lowering `inference.threshold` raises SP recall, which stops tracking at more addresses (fewer false-positive ML addresses, at the risk of missed ones). Tests: `test_spd_gnn.py`.

### Feedback loop
`build-graphx --mode initial` → `build-sp-graphs` → `train-spd-gnn` → `predict-sp` → `build-graphx --mode updated`. Predictions for the 300–2,000-transfer candidates replace the heuristic, which gives the "Updated GraphX Fund Tracking" of the thesis pipeline.

## RP1 SP2 — Multi-dimensional suspicion (`scoring/`)
Network = EMDG edges. Topology uses all transfer types; the amount-based β and γ use ETH transfers (D3). Heist set S = GraphX ML addresses.

| Thesis eq. | Definition | Code |
|---|---|---|
| (1) | α_i(S)=Σ_{j∈S}e_ji / Σ_{k∈V}e_ki | `topological.alpha`; degree, clustering and density pre-features in `structural_features` |
| (2) | SCORE(i)_{T^k} = 2Σ j·a_j/(dΣa_j) − (d+1)/d over d = ⌈30 d / 4 d⌉ = 8 time-ordered segments | `temporal.gini_segment_score`, `month_scores` (D1, D2) |
| TxSpike | awakening/peak recursion on the amount histogram | `temporal.txspike` (port of HoloScope `recurFindAwakePt`, multiburst bound 0.5) |
| (3) | Φ[T_i(S)] = Σ_(o,p) sl·Δa Σ_{t∈T_S^i} I(t∈[t_o,t_p])·SCORE | per-edge weights `burst_edge_weights × SCORE` |
| (4) | β_i(S) = Φ[T_i(S)] / Φ[T_i(V)], clipped to [0,1] (D4) | `SuspicionModel.components` |
| (5) | γ_i(S) = bal·KL[R_i(S) ‖ R_i(V∖S)]; R = A([t−2d,t+2d]) / A(month) | `monetary.window_ratings`, `kl_smoothed` (+1 prior), `balance_factor` (+1); max-normalised over V (D4) |
| (6) | f_i(S) = Σ_{j∈S} e_ji · b^{α+β+γ−3}, b = 32 | `SuspicionModel.f` |
| (7) | g(S) = Σ_{i∈S} f_i(S) / |S| | `SuspicionModel.g` |

Every score row in `suspicion_scores.csv` lists its inputs: η_S, η_V, Φ_S, Φ_V, bursts, month scores, rating histograms, bal, KL, and the γ normaliser.

Note on β: when an account is active in a single month, its SCORE is constant and cancels in Φ_S/Φ_V. The Gini weighting (DenseFlow+ vs DenseFlow) therefore only changes β for accounts active across several months. This is a property of the published formula, not an implementation shortcut.

Ablation: dropping a dimension removes its term and lowers the offset (`b^(α+γ−2)`). See `evaluation/ablation.py`.

## RP1 SP3 — Dense subgraph and maximum flow (`detection/`)
* **Algorithm 2** (`dense_subgraph.py`): S₀ = V, with the min priority tree from `priority_tree.py`. Each step peels the minimum f_i(S) and updates only the neighbours that the removed node pointed to, in O(deg · log|V|) (`SuspicionModel.remove`). The function returns argmax g(S). Tests compare it against brute force on a small graph (DenseFlow Theorem 1 bound) and check that incremental updates equal full recomputation.
* **Algorithm 3** (`max_flow.py`): OR-Tools `SimpleMaxFlow` with one arc per ETH transfer and integer capacities of 1e-9 ETH (D11), solved for each v ∈ S*. Capacity and conservation constraints are verified for every target, and flows are decomposed into paths that list the transfer hashes they use. F = nodes carrying positive flow; M = S* ∪ F. The estimated illicit fund flow is the joint max flow to all of S* through a super-sink, so shared capacity is counted once. Multiple seeds go through a super-source (D12). Tests: `test_max_flow.py`, using both the OR-Tools and NetworkX solvers.
* **LaunderNet output** (`pipeline.laundernet_final_output`): the original source account(s); intermediate laundering addresses (M minus SP roles and seeds); detected SPs; terminal SPs, including those reached by the flow; S*; the paths; the estimated illicit flow; the complete set M; and the evidence hashes.

## Evaluation (`evaluation/`)
* Precision, Recall, F1: `metrics.prf`. A zero denominator gives `None`, never a fake 1.0.
* MCR: `mcr.money_coverage_ratio`. The default `code` variant is ETH sent by M_pred divided by ETH sent by M_true, capped at 1 (DenseFlow_Tool `Check.py`). `paper` is the printed DenseFlow+ formula. Only EOA and internal ETH transfers count, excluding failed transfers, zero values and self-transfers. `uncapped` is always reported.
* Expansion rate: `|O∖B| / |B|` against ETTracker, together with `additional_verified` (in the ground truth) and `additional_unverified`. New addresses are never assumed criminal.

## Corrections (corrected run)
* **Suspicion normalisers** are computed once on the full network V and frozen (checked during peeling).
  γ_i = bal_i·KL_i / ln(n_i + B), using the bound KL(+1 prior) ≤ ln(n_i + B), so γ ∈ [0,1].
  β uses non-negative Gini-concentration edge weights, so 0 ≤ Φ_S ≤ Φ_V.
  Clipping is a recorded safeguard (`diagnostics`); `strict: true` raises instead.
* **TxSpike** (DenseFlow+ Alg. 1) is a separate code path from **MultiBurst** (DenseFlow).
* **Fan-out filter**: leaf recipients of a batched transfer whose received amounts are all dust (asset-aware) are marked `fanout_dust`. They are kept as evidence, not enqueued, not scored.
* **Dense subgraph = ranking only.** Final set = GraphX ∪ addresses added by max flow + **bounded backward search (Alg. 5, max 1 layer)**, with per-address provenance.
* **SPD-GNN**: root-only labels; leave-one-case-out; (case, root) identity; validation-tuned F2 threshold; reproducible fold checkpoints.
