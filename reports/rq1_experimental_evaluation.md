# RQ1 Experimental Evaluation — LaunderNet (corrected run)
_Generated from `results` by `python -m laundernet.cli report-rq1`. Every value comes from result files; N/A = not computable or not run._
## 1. Experimental setup
* Cases: AscendEXHacker, BitmartHack, CreamFinance, EasyfiHacker, HarvestFinance, NexusMutualHacker, VulcanForged, FakeMetadiumPresale, PlusTokenPonzi, UpbitHack, BybitExploiter
* Configuration snapshot: `config_snapshot/` in the run directory
* GraphX depth: see the `graphx_max_expanded_hop` / `graphx_max_node_hop` columns in Section 11 (seed = hop 0).
* Environment: see `training/spd_gnn_training.json → environment`.
## 2. Dataset and ground truth
Reference A (ETTracker published) and Reference B (independently verified) are kept separate. Reference A favours the ETTracker baseline.

| case | ref_A_source | ref_A_addresses | ref_A_invalid | ref_A_duplicates | ref_A_in_input | ref_A_missing_from_input | ref_B_available | ref_B_addresses | overlap_A_B |
|---|---|---|---|---|---|---|---|---|---|
| AscendEXHacker | ettracker_published_trackresult | 74 | 0 | 0 | 21 | 53 | no | N/A | N/A |
| BitmartHack | ettracker_published_trackresult | 6 | 0 | 0 | 5 | 1 | no | N/A | N/A |
| CreamFinance | ettracker_published_trackresult | 35 | 0 | 0 | 3 | 32 | no | N/A | N/A |
| EasyfiHacker | ettracker_published_trackresult | 1,858 | 0 | 0 | 91 | 1,767 | no | N/A | N/A |
| HarvestFinance | ettracker_published_trackresult | 27 | 0 | 0 | 12 | 15 | no | N/A | N/A |
| NexusMutualHacker | ettracker_published_trackresult | 10 | 0 | 0 | 5 | 5 | no | N/A | N/A |
| VulcanForged | ettracker_published_trackresult | 28 | 0 | 0 | 18 | 10 | no | N/A | N/A |
| FakeMetadiumPresale | ettracker_published_trackresult | 3,143 | 0 | 0 | 2 | 3,141 | no | N/A | N/A |
| PlusTokenPonzi | ettracker_published_trackresult | 32,017 | 0 | 0 | 18 | 31,999 | no | N/A | N/A |
| UpbitHack | ettracker_published_trackresult | 19,766 | 0 | 0 | 14 | 19,752 | no | N/A | N/A |
| BybitExploiter | ettracker_published_trackresult | 19,345 | 0 | 0 | 9,181 | 10,164 | no | N/A | N/A |

### Evaluation-universe bookkeeping (Bug 4)
Universe = every address of the case's normalized transfers (EOA + internal + token) plus the seeds. FN are split into missing input data vs. detection.

| case | ground_truth_total | ground_truth_in_input_graph | ground_truth_outside_input_graph | graphx_detected_addresses | graphx_true_positives | graphx_false_positives | graphx_false_negatives | final_detected_addresses | final_true_positives | final_false_positives | final_false_negatives | fn_missing_input_data | universe | fanout_marked_total | fanout_marked_in_reference_A |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| AscendEXHacker | 74 | 21 | 53 | 3 | 3 | 0 | 71 | 8 | 4 | 4 | 70 | 53 | all addresses of the normalized transfers (EOA+internal+token) + seeds | 0 | 0 |
| BitmartHack | 6 | 5 | 1 | 1 | 1 | 0 | 5 | 189 | 4 | 185 | 2 | 1 | all addresses of the normalized transfers (EOA+internal+token) + seeds | 0 | 0 |
| CreamFinance | 35 | 3 | 32 | 3 | 3 | 0 | 32 | 230 | 3 | 227 | 32 | 32 | all addresses of the normalized transfers (EOA+internal+token) + seeds | 0 | 0 |
| EasyfiHacker | 1,858 | 91 | 1,767 | 653 | 63 | 590 | 1,795 | 728 | 63 | 665 | 1,795 | 1,767 | all addresses of the normalized transfers (EOA+internal+token) + seeds | 1,787 | 2 |
| HarvestFinance | 27 | 12 | 15 | 2,691 | 10 | 2,681 | 17 | 2,691 | 10 | 2,681 | 17 | 15 | all addresses of the normalized transfers (EOA+internal+token) + seeds | 7,172 | 0 |
| NexusMutualHacker | 10 | 5 | 5 | 5 | 4 | 1 | 6 | 9 | 4 | 5 | 6 | 5 | all addresses of the normalized transfers (EOA+internal+token) + seeds | 0 | 0 |
| VulcanForged | 28 | 18 | 10 | 8 | 7 | 1 | 21 | 28 | 7 | 21 | 21 | 10 | all addresses of the normalized transfers (EOA+internal+token) + seeds | 0 | 0 |
| FakeMetadiumPresale | 3,143 | 2 | 3,141 | 1 | 1 | 0 | 3,142 | 96 | 1 | 95 | 3,142 | 3,141 | all addresses of the normalized transfers (EOA+internal+token) + seeds | 0 | 0 |
| PlusTokenPonzi | 32,017 | 18 | 31,999 | 3,614 | 9 | 3,605 | 32,008 | 4,042 | 9 | 4,033 | 32,008 | 31,999 | all addresses of the normalized transfers (EOA+internal+token) + seeds | 3,824 | 0 |
| UpbitHack | 19,766 | 14 | 19,752 | 10 | 10 | 0 | 19,756 | 35 | 11 | 24 | 19,755 | 19,752 | all addresses of the normalized transfers (EOA+internal+token) + seeds | 0 | 0 |
| BybitExploiter | 19,345 | 9,181 | 10,164 | 25,567 | 5,258 | 20,309 | 14,087 | 25,572 | 5,258 | 20,314 | 14,087 | 10,164 | all addresses of the normalized transfers (EOA+internal+token) + seeds | 127,283 | 1,623 |

## 3. GraphX / UMDG comparison
| case | method | ml_addresses | ml_transactions | sp_addresses | labeled_sp | precision | recall_end_to_end | f1 |
|---|---|---|---|---|---|---|---|---|
| AscendEXHacker | ETTracker | 3 | 232 | 102.000 | 101.000 | 1.000 | 0.041 | 0.078 |
| AscendEXHacker | UMDG | 24 | 484 | 152.000 | 152.000 | 0.833 | 0.270 | 0.408 |
| AscendEXHacker | GraphX | 3 | 232 | 102.000 | 101.000 | 1.000 | 0.041 | 0.078 |
| BitmartHack | ETTracker | 1 | 200 | 108.000 | 106.000 | 1.000 | 0.167 | 0.286 |
| BitmartHack | UMDG | 6 | 539 | 120.000 | 119.000 | 0.500 | 0.500 | 0.500 |
| BitmartHack | GraphX | 1 | 200 | 108.000 | 106.000 | 1.000 | 0.167 | 0.286 |
| BybitExploiter | ETTracker | 100,126 | 200,497 | 682.000 | 112.000 | 0.049 | 0.255 | 0.082 |
| BybitExploiter | UMDG | 100,398 | 221,631 | 409.000 | 112.000 | 0.049 | 0.255 | 0.082 |
| BybitExploiter | GraphX | 25,567 | 56,054 | 348.000 | 190.000 | 0.206 | 0.272 | 0.234 |
| CreamFinance | ETTracker | 3 | 135 | 25.000 | 25.000 | 1.000 | 0.086 | 0.158 |
| CreamFinance | UMDG | 3 | 135 | 25.000 | 25.000 | 1.000 | 0.086 | 0.158 |
| CreamFinance | GraphX | 3 | 135 | 25.000 | 25.000 | 1.000 | 0.086 | 0.158 |
| EasyfiHacker | ETTracker | 2,438 | 5,628 | 1,483 | 1,472 | 0.026 | 0.034 | 0.029 |
| EasyfiHacker | UMDG | 2,226 | 3,598 | 313.000 | 300.000 | 0.030 | 0.036 | 0.032 |
| EasyfiHacker | GraphX | 653 | 5,610 | 1,483 | 1,472 | 0.096 | 0.034 | 0.050 |
| FakeMetadiumPresale | ETTracker | 1 | 1 | 0.000 | 0.000 | 1.000 | 0.000 | 0.001 |
| FakeMetadiumPresale | UMDG | 1 | 1 | 0.000 | 0.000 | 1.000 | 0.000 | 0.001 |
| FakeMetadiumPresale | GraphX | 1 | 1 | 0.000 | 0.000 | 1.000 | 0.000 | 0.001 |
| HarvestFinance | ETTracker | 9,863 | 112 | 5.000 | 5.000 | 0.001 | 0.370 | 0.002 |
| HarvestFinance | UMDG | 9,863 | 112 | 5.000 | 5.000 | 0.001 | 0.370 | 0.002 |
| HarvestFinance | GraphX | 2,691 | 112 | 5.000 | 5.000 | 0.004 | 0.370 | 0.007 |
| NexusMutualHacker | ETTracker | 5 | 64 | 21.000 | 21.000 | 0.800 | 0.400 | 0.533 |
| NexusMutualHacker | UMDG | 4 | 63 | 22.000 | 21.000 | 1.000 | 0.400 | 0.571 |
| NexusMutualHacker | GraphX | 5 | 64 | 21.000 | 21.000 | 0.800 | 0.400 | 0.533 |
| PlusTokenPonzi | ETTracker | 7,438 | 61,759 | 113.000 | 112.000 | 0.001 | 0.000 | 0.000 |
| PlusTokenPonzi | UMDG | 2,201 | 3,591 | 72.000 | 61.000 | 0.003 | 0.000 | 0.000 |
| PlusTokenPonzi | GraphX | 3,614 | 61,735 | 113.000 | 112.000 | 0.002 | 0.000 | 0.001 |
| UpbitHack | ETTracker | 10 | 39 | 0.000 | 0.000 | 1.000 | 0.001 | 0.001 |
| UpbitHack | UMDG | 10 | 39 | 0.000 | 0.000 | 1.000 | 0.001 | 0.001 |
| UpbitHack | GraphX | 10 | 39 | 0.000 | 0.000 | 1.000 | 0.001 | 0.001 |
| VulcanForged | ETTracker | 8 | 136 | 14.000 | 12.000 | 0.875 | 0.250 | 0.389 |
| VulcanForged | UMDG | 25 | 809 | 22.000 | 22.000 | 0.720 | 0.643 | 0.679 |
| VulcanForged | GraphX | 8 | 136 | 14.000 | 12.000 | 0.875 | 0.250 | 0.389 |

### Fan-out / dust filter (Bug 2)
| case | enabled | recipients_marked | transfers_to_marked | token_transfers_to_marked | eth_value_to_marked |
|---|---|---|---|---|---|
| AscendEXHacker | yes | 0 | 0 | 0 | 0.000 |
| BitmartHack | yes | 0 | 0 | 0 | 0.000 |
| CreamFinance | yes | 0 | 0 | 0 | 0.000 |
| EasyfiHacker | yes | 1,807 | 1,979 | 1,833 | 0.892 |
| HarvestFinance | yes | 7,172 | 8,862 | 8,862 | 0.000 |
| NexusMutualHacker | yes | 0 | 0 | 0 | 0.000 |
| VulcanForged | yes | 0 | 0 | 0 | 0.000 |
| FakeMetadiumPresale | yes | 0 | 0 | 0 | 0.000 |
| PlusTokenPonzi | yes | 3,829 | 3,934 | 3,893 | 0.788 |
| UpbitHack | yes | 0 | 0 | 0 | 0.000 |
| BybitExploiter | yes | 176,740 | 263,458 | 263,458 | 0.000 |

Sensitivity (`fanout_sensitivity.csv`): filter disabled vs. best-F1 setting per case (best-F1 is shown for analysis only; the reported run uses the configured setting).

| case | enabled | max_recipients_per_hash | max_recipients_per_source | min_leaf_eth | min_leaf_token_share | marked_recipients | graphx_ml_addresses | precision | recall | f1 |
|---|---|---|---|---|---|---|---|---|---|---|
| HarvestFinance | no | N/A | N/A | N/A | N/A | 0 | 9,863 | 0.001 | 0.370 | 0.002 |
| HarvestFinance | yes | 10.000 | 100.000 | 0.050 | 0.010 | 9,085 | 778 | 0.013 | 0.370 | 0.025 |

## 4. SPD-GNN evaluation (leave-one-case-out)
| held_out | status | test_roots | pos | neg | precision | recall | f1 | threshold | pos_weight_raw | pos_weight_used | addr_disjoint_recall | train_s | infer_s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| AscendEXHacker | ok | 175 | 151 | 24 | 0.858 | 0.960 | 0.906 | 0.150 | 52.956 | 52.956 | 0.946 | 401.380 | 0.032 |
| BitmartHack | ok | 123 | 117 | 6 | 0.951 | 0.991 | 0.971 | 0.900 | 50.061 | 50.061 | 0.988 | 515.040 | 0.029 |
| BybitExploiter | ok | 25,458 | 33 | 25,425 | 0.015 | 0.606 | 0.029 | 0.560 | 6.520 | 6.520 | 0.455 | 154.800 | 3.910 |
| CreamFinance | ok | 27 | 24 | 3 | 0.909 | 0.833 | 0.870 | 0.750 | 43.317 | 43.317 | 0.769 | 686.600 | 0.009 |
| EasyfiHacker | ok | 762 | 295 | 467 | 0.759 | 0.959 | 0.847 | 0.860 | 70.194 | 70.194 | 0.953 | 702.580 | 0.165 |
| FakeMetadiumPresale | ok | 1 | 0 | 1 | N/A | N/A | N/A | 0.240 | 41.820 | 41.820 | N/A | 813.520 | 0.010 |
| HarvestFinance | ok | 2,691 | 0 | 2,691 | 0.000 | N/A | 0.000 | 0.440 | 38.054 | 38.054 | N/A | 704.330 | 0.354 |
| NexusMutualHacker | ok | 25 | 21 | 4 | 1.000 | 0.714 | 0.833 | 0.660 | 43.095 | 43.095 | 0.818 | 933.910 | 0.009 |
| PlusTokenPonzi | ok | 1,262 | 52 | 1,210 | 0.257 | 0.519 | 0.344 | 0.170 | 43.265 | 43.265 | 0.368 | 507.490 | 0.181 |
| UpbitHack | ok | 10 | 0 | 10 | N/A | N/A | N/A | 0.410 | 41.809 | 41.809 | N/A | 847.440 | 0.009 |
| VulcanForged | ok | 46 | 21 | 25 | 0.500 | 1.000 | 0.667 | 0.750 | 43.065 | 43.065 | 1.000 | 908.790 | 0.012 |

Pooled held-out confusion matrix [[TN, FP], [FN, TP]]: `[[28300, 1566], [67, 647]]` (support 30580); macro over folds: {'precision': '0.583', 'recall': '0.823', 'f1': '0.607'}.
Evaluation reproduced from checkpoints + manifest: **yes**.

Leakage audit — SP roots that are also roots in other cases:

| case | sp_roots | also_root_in_other_cases |
|---|---|---|
| AscendEXHacker | 151 | 39 |
| BitmartHack | 117 | 32 |
| BybitExploiter | 33 | 11 |
| CreamFinance | 24 | 11 |
| EasyfiHacker | 295 | 61 |
| FakeMetadiumPresale | 0 | 0 |
| HarvestFinance | 0 | 0 |
| NexusMutualHacker | 21 | 10 |
| PlusTokenPonzi | 52 | 14 |
| UpbitHack | 0 | 0 |
| VulcanForged | 21 | 14 |

### Candidate coverage
| case | unknown_in_graphx | with_history | in_range | sp_graphs | pred_sp | pred_non_sp | agree_ettracker_sp | independently_verified |
|---|---|---|---|---|---|---|---|---|
| AscendEXHacker | 27 | 3 | 2 | 2 | 2 | 0 | 0.000 | N/A |
| BitmartHack | 12 | 7 | 3 | 3 | 3 | 0 | 0.000 | N/A |
| CreamFinance | 4 | 2 | 0 | 0 | 0 | 0 | N/A | N/A |
| EasyfiHacker | 5,014 | 98 | 19 | 19 | 12 | 7 | 1.000 | N/A |
| HarvestFinance | 18,024 | 11 | 1 | 1 | 0 | 1 | 0.000 | N/A |
| NexusMutualHacker | 9 | 5 | 1 | 1 | 0 | 1 | 0.000 | N/A |
| VulcanForged | 27 | 8 | 2 | 2 | 2 | 0 | 0.000 | N/A |
| FakeMetadiumPresale | 1 | 1 | 0 | 0 | 0 | 0 | N/A | N/A |
| PlusTokenPonzi | 4,008 | 27 | 14 | 14 | 1 | 13 | 0.000 | N/A |
| UpbitHack | 9 | 3 | 0 | 0 | 0 | 0 | N/A | N/A |
| BybitExploiter | 238,458 | 12,260 | 1,519 | 1,519 | 570 | 949 | 0.000 | N/A |

## 5. Suspicion scoring (Bug 1 checks)
All normalised terms must lie in [0,1]; `violations` counts values outside the range before the safeguard clip.

| case | variant | range_checks | violations | nonfinite | clip_alpha | clip_beta | clip_gamma | max_alpha | max_beta | max_gamma |
|---|---|---|---|---|---|---|---|---|---|---|
| AscendEXHacker | graphx | 354 | 0 | 0 | 0 | 0 | 0 | 1.0000 | 1.0000 | 0.0279 |
| AscendEXHacker | graphx_nospd | 753 | 0 | 0 | 0 | 0 | 0 | 1.0000 | 1.0000 | 0.0335 |
| BitmartHack | graphx | 657 | 0 | 0 | 0 | 0 | 0 | 1.0000 | 1.0000 | 0.0276 |
| BitmartHack | graphx_nospd | 2,145 | 0 | 0 | 0 | 0 | 0 | 1.0000 | 1.0000 | 0.0627 |
| CreamFinance | graphx | 141 | 0 | 0 | 0 | 0 | 0 | 1.0000 | 1.0000 | 0.0268 |
| CreamFinance | graphx_nospd | 141 | 0 | 0 | 0 | 0 | 0 | 1.0000 | 1.0000 | 0.0268 |
| EasyfiHacker | graphx | 13,842 | 0 | 0 | 0 | 0 | 0 | 1.0000 | 1.0000 | 0.0786 |
| EasyfiHacker | graphx_nospd | 28,575 | 0 | 0 | 0 | 0 | 0 | 1.0000 | 1.0000 | 0.1952 |
| HarvestFinance | graphx | 9,426 | 0 | 0 | 0 | 0 | 0 | 1.0000 | 1.0000 | 0.0230 |
| HarvestFinance | graphx_nospd | 9,426 | 0 | 0 | 0 | 0 | 0 | 1.0000 | 1.0000 | 0.0230 |
| NexusMutualHacker | graphx | 147 | 0 | 0 | 0 | 0 | 0 | 1.0000 | 1.0000 | 0.0279 |
| NexusMutualHacker | graphx_nospd | 147 | 0 | 0 | 0 | 0 | 0 | 1.0000 | 1.0000 | 0.0279 |
| VulcanForged | graphx | 129 | 0 | 0 | 0 | 0 | 0 | 1.0000 | 1.0000 | 0.0268 |
| VulcanForged | graphx_nospd | 300 | 0 | 0 | 0 | 0 | 0 | 1.0000 | 1.0000 | 0.1375 |
| FakeMetadiumPresale | graphx | 3 | 0 | 0 | 0 | 0 | 0 | 1.0000 | 0.0000 | 0.0136 |
| FakeMetadiumPresale | graphx_nospd | 3 | 0 | 0 | 0 | 0 | 0 | 1.0000 | 0.0000 | 0.0136 |
| PlusTokenPonzi | graphx | 37,812 | 0 | 0 | 0 | 0 | 0 | 1.0000 | 1.0000 | 0.1573 |
| PlusTokenPonzi | graphx_nospd | 38,001 | 0 | 0 | 0 | 0 | 0 | 1.0000 | 1.0000 | 0.1573 |
| UpbitHack | graphx | 30 | 0 | 0 | 0 | 0 | 0 | 1.0000 | 1.0000 | 0.0279 |
| UpbitHack | graphx_nospd | 30 | 0 | 0 | 0 | 0 | 0 | 1.0000 | 1.0000 | 0.0279 |
| BybitExploiter | graphx | 90,828 | 0 | 0 | 0 | 0 | 0 | 1.0000 | 1.0000 | 0.3633 |
| BybitExploiter | graphx_nospd | 91,770 | 0 | 0 | 0 | 0 | 0 | 1.0000 | 1.0000 | 0.3633 |

## 6. Dense subgraph and maximum flow
| case | variant | S_dense | edges | density | g_best | initial_size | runtime_s | fanout_edges_excluded | max_flow_paths | est_flow_eth | backward_added | backward_max_hop |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| AscendEXHacker | graphx | 5 | 119 | 0.250 | 0.577 | 108 | 0.009 | 0 | 11.000 | 1,529 | 13.000 | 1.000 |
| AscendEXHacker | graphx_nospd | 38 | 412 | 0.047 | 0.112 | 180 | 0.022 | 0 | N/A | N/A | N/A | N/A |
| BitmartHack | graphx | 3 | 153 | 0.500 | 0.843 | 115 | 0.019 | 0 | 5.000 | 18,085 | 222.000 | 1.000 |
| BitmartHack | graphx_nospd | 6 | 443 | 0.133 | 2.306 | 331 | 0.079 | 0 | N/A | N/A | N/A | N/A |
| CreamFinance | graphx | 29 | 103 | 0.059 | 0.067 | 30 | 0.004 | 0 | 6.000 | 5,759 | 497.000 | 1.000 |
| CreamFinance | graphx_nospd | 29 | 103 | 0.059 | 0.067 | 30 | 0.004 | 0 | N/A | N/A | N/A | N/A |
| EasyfiHacker | graphx | 5 | 419 | 0.300 | 1.509 | 4,935 | 0.704 | 1,932 | 250.000 | 710.401 | 522.000 | 1.000 |
| EasyfiHacker | graphx_nospd | 8 | 1,085 | 0.375 | 1.478 | 26,953 | 5.381 | 23,973 | N/A | N/A | N/A | N/A |
| HarvestFinance | graphx | 9 | 18 | 0.056 | 0.002 | 10,858 | 1.992 | 8,862 | 0.000 | 0.000 | 0.000 | 1.000 |
| HarvestFinance | graphx_nospd | 9 | 18 | 0.056 | 0.002 | 10,858 | 1.976 | 8,862 | N/A | N/A | N/A | N/A |
| NexusMutualHacker | graphx | 10 | 104 | 0.156 | 0.241 | 31 | 0.005 | 0 | 130.000 | 6,490 | 17.000 | 1.000 |
| NexusMutualHacker | graphx_nospd | 10 | 104 | 0.156 | 0.241 | 31 | 0.005 | 0 | N/A | N/A | N/A | N/A |
| VulcanForged | graphx | 25 | 298 | 0.080 | 0.303 | 25 | 0.005 | 0 | 23.000 | 200.880 | 100.000 | 1.000 |
| VulcanForged | graphx_nospd | 3 | 291 | 0.500 | 1.454 | 50 | 0.021 | 0 | N/A | N/A | N/A | N/A |
| FakeMetadiumPresale | graphx | 2 | 1 | 0.500 | 0.001 | 2 | 0.000 | 0 | 1.000 | 9.000 | 101.000 | 1.000 |
| FakeMetadiumPresale | graphx_nospd | 2 | 1 | 0.500 | 0.001 | 2 | 0.000 | 0 | N/A | N/A | N/A | N/A |
| PlusTokenPonzi | graphx | 10 | 402 | 0.233 | 0.440 | 9,762 | 1.729 | 3,943 | 0.000 | 0.000 | 1,202 | 1.000 |
| PlusTokenPonzi | graphx_nospd | 10 | 402 | 0.233 | 0.440 | 9,822 | 1.722 | 3,963 | N/A | N/A | N/A | N/A |
| UpbitHack | graphx | 8 | 30 | 0.179 | 0.129 | 10 | 0.002 | 0 | 29.000 | 342,300 | 27.000 | 1.000 |
| UpbitHack | graphx_nospd | 8 | 30 | 0.179 | 0.129 | 10 | 0.002 | 0 | N/A | N/A | N/A | N/A |
| BybitExploiter | graphx | 6 | 43 | 0.200 | 0.201 | 113,099 | 23.366 | 275,122 | 2.000 | 1.000 | 11.000 | 1.000 |
| BybitExploiter | graphx_nospd | 6 | 43 | 0.200 | 0.201 | 114,451 | 23.784 | 276,298 | N/A | N/A | N/A | N/A |

### Stage-wise evaluation of the LaunderNet output (GraphX → dense → max-flow/backward → final)
| case | method | stage | addresses | precision | recall_end_to_end | f1 | fn_missing_data | fn_algorithm |
|---|---|---|---|---|---|---|---|---|
| AscendEXHacker | LaunderNet - SPD-GNN | graphx | 24 | 0.833 | 0.270 | 0.408 | 53 | 1 |
| AscendEXHacker | LaunderNet - SPD-GNN | dense | 17 | 0.824 | 0.189 | 0.308 | 53 | 7 |
| AscendEXHacker | LaunderNet - SPD-GNN | maxflow_connected | 10 | 1.000 | 0.135 | 0.238 | 53 | 11 |
| AscendEXHacker | LaunderNet - SPD-GNN | backward_added | 4 | 0.000 | 0.000 | 0.000 | 53 | 21 |
| AscendEXHacker | LaunderNet - SPD-GNN | path_added | 4 | 0.000 | 0.000 | 0.000 | 53 | 21 |
| AscendEXHacker | LaunderNet - SPD-GNN | final | 28 | 0.714 | 0.270 | 0.392 | 53 | 1 |
| AscendEXHacker | LaunderNet | graphx | 3 | 1.000 | 0.041 | 0.078 | 53 | 18 |
| AscendEXHacker | LaunderNet | dense | 1 | 1.000 | 0.014 | 0.027 | 53 | 20 |
| AscendEXHacker | LaunderNet | maxflow_connected | 1 | 1.000 | 0.014 | 0.027 | 53 | 20 |
| AscendEXHacker | LaunderNet | backward_added | 5 | 0.200 | 0.014 | 0.025 | 53 | 20 |
| AscendEXHacker | LaunderNet | path_added | 5 | 0.200 | 0.014 | 0.025 | 53 | 20 |
| AscendEXHacker | LaunderNet | final | 8 | 0.500 | 0.054 | 0.098 | 53 | 17 |
| BitmartHack | LaunderNet - SPD-GNN | graphx | 93 | 0.032 | 0.500 | 0.061 | 1 | 2 |
| BitmartHack | LaunderNet - SPD-GNN | dense | 1 | 1.000 | 0.167 | 0.286 | 1 | 4 |
| BitmartHack | LaunderNet - SPD-GNN | maxflow_connected | 2 | 1.000 | 0.333 | 0.500 | 1 | 3 |
| BitmartHack | LaunderNet - SPD-GNN | backward_added | 45 | 0.089 | 0.667 | 0.157 | 1 | 1 |
| BitmartHack | LaunderNet - SPD-GNN | path_added | 36 | 0.056 | 0.333 | 0.095 | 1 | 3 |
| BitmartHack | LaunderNet - SPD-GNN | final | 129 | 0.039 | 0.833 | 0.074 | 1 | 0 |
| BitmartHack | LaunderNet | graphx | 1 | 1.000 | 0.167 | 0.286 | 1 | 4 |
| BitmartHack | LaunderNet | dense | 1 | 1.000 | 0.167 | 0.286 | 1 | 4 |
| BitmartHack | LaunderNet | maxflow_connected | 1 | 1.000 | 0.167 | 0.286 | 1 | 4 |
| BitmartHack | LaunderNet | backward_added | 188 | 0.016 | 0.500 | 0.031 | 1 | 2 |
| BitmartHack | LaunderNet | path_added | 188 | 0.016 | 0.500 | 0.031 | 1 | 2 |
| BitmartHack | LaunderNet | final | 189 | 0.021 | 0.667 | 0.041 | 1 | 1 |
| CreamFinance | LaunderNet - SPD-GNN | graphx | 3 | 1.000 | 0.086 | 0.158 | 32 | 0 |
| CreamFinance | LaunderNet - SPD-GNN | dense | 3 | 1.000 | 0.086 | 0.158 | 32 | 0 |
| CreamFinance | LaunderNet - SPD-GNN | maxflow_connected | 3 | 1.000 | 0.086 | 0.158 | 32 | 0 |
| CreamFinance | LaunderNet - SPD-GNN | backward_added | 227 | 0.000 | 0.000 | 0.000 | 32 | 3 |
| CreamFinance | LaunderNet - SPD-GNN | path_added | 227 | 0.000 | 0.000 | 0.000 | 32 | 3 |
| CreamFinance | LaunderNet - SPD-GNN | final | 230 | 0.013 | 0.086 | 0.023 | 32 | 0 |
| CreamFinance | LaunderNet | graphx | 3 | 1.000 | 0.086 | 0.158 | 32 | 0 |
| CreamFinance | LaunderNet | dense | 3 | 1.000 | 0.086 | 0.158 | 32 | 0 |
| CreamFinance | LaunderNet | maxflow_connected | 3 | 1.000 | 0.086 | 0.158 | 32 | 0 |
| CreamFinance | LaunderNet | backward_added | 227 | 0.000 | 0.000 | 0.000 | 32 | 3 |
| CreamFinance | LaunderNet | path_added | 227 | 0.000 | 0.000 | 0.000 | 32 | 3 |
| CreamFinance | LaunderNet | final | 230 | 0.013 | 0.086 | 0.023 | 32 | 0 |
| EasyfiHacker | LaunderNet - SPD-GNN | graphx | 3,760 | 0.018 | 0.037 | 0.025 | 1,767 | 22 |
| EasyfiHacker | LaunderNet - SPD-GNN | dense | 1 | 0.000 | 0.000 | 0.000 | 1,767 | 91 |
| EasyfiHacker | LaunderNet - SPD-GNN | maxflow_connected | 19 | 0.211 | 0.002 | 0.004 | 1,767 | 87 |
| EasyfiHacker | LaunderNet - SPD-GNN | backward_added | 122 | 0.049 | 0.003 | 0.006 | 1,767 | 85 |
| EasyfiHacker | LaunderNet - SPD-GNN | path_added | 94 | 0.000 | 0.000 | 0.000 | 1,767 | 91 |
| EasyfiHacker | LaunderNet - SPD-GNN | final | 3,854 | 0.018 | 0.037 | 0.024 | 1,767 | 22 |
| EasyfiHacker | LaunderNet | graphx | 653 | 0.096 | 0.034 | 0.050 | 1,767 | 28 |
| EasyfiHacker | LaunderNet | dense | 1 | 1.000 | 0.001 | 0.001 | 1,767 | 90 |
| EasyfiHacker | LaunderNet | maxflow_connected | 13 | 0.231 | 0.002 | 0.003 | 1,767 | 88 |
| EasyfiHacker | LaunderNet | backward_added | 85 | 0.035 | 0.002 | 0.003 | 1,767 | 88 |
| EasyfiHacker | LaunderNet | path_added | 75 | 0.000 | 0.000 | 0.000 | 1,767 | 91 |
| EasyfiHacker | LaunderNet | final | 728 | 0.087 | 0.034 | 0.049 | 1,767 | 28 |
| HarvestFinance | LaunderNet - SPD-GNN | graphx | 2,691 | 0.004 | 0.370 | 0.007 | 15 | 2 |
| HarvestFinance | LaunderNet - SPD-GNN | dense | 9 | 0.000 | 0.000 | 0.000 | 15 | 12 |
| HarvestFinance | LaunderNet - SPD-GNN | maxflow_connected | 0 | N/A | 0.000 | N/A | 15 | 12 |
| HarvestFinance | LaunderNet - SPD-GNN | backward_added | 0 | N/A | 0.000 | N/A | 15 | 12 |
| HarvestFinance | LaunderNet - SPD-GNN | path_added | 0 | N/A | 0.000 | N/A | 15 | 12 |
| HarvestFinance | LaunderNet - SPD-GNN | final | 2,691 | 0.004 | 0.370 | 0.007 | 15 | 2 |
| HarvestFinance | LaunderNet | graphx | 2,691 | 0.004 | 0.370 | 0.007 | 15 | 2 |
| HarvestFinance | LaunderNet | dense | 9 | 0.000 | 0.000 | 0.000 | 15 | 12 |
| HarvestFinance | LaunderNet | maxflow_connected | 0 | N/A | 0.000 | N/A | 15 | 12 |
| HarvestFinance | LaunderNet | backward_added | 0 | N/A | 0.000 | N/A | 15 | 12 |
| HarvestFinance | LaunderNet | path_added | 0 | N/A | 0.000 | N/A | 15 | 12 |
| HarvestFinance | LaunderNet | final | 2,691 | 0.004 | 0.370 | 0.007 | 15 | 2 |
| NexusMutualHacker | LaunderNet - SPD-GNN | graphx | 5 | 0.800 | 0.400 | 0.533 | 5 | 1 |
| NexusMutualHacker | LaunderNet - SPD-GNN | dense | 1 | 1.000 | 0.100 | 0.182 | 5 | 4 |
| NexusMutualHacker | LaunderNet - SPD-GNN | maxflow_connected | 2 | 1.000 | 0.200 | 0.333 | 5 | 3 |
| NexusMutualHacker | LaunderNet - SPD-GNN | backward_added | 5 | 0.200 | 0.100 | 0.133 | 5 | 4 |
| NexusMutualHacker | LaunderNet - SPD-GNN | path_added | 4 | 0.000 | 0.000 | 0.000 | 5 | 5 |
| NexusMutualHacker | LaunderNet - SPD-GNN | final | 9 | 0.444 | 0.400 | 0.421 | 5 | 1 |
| NexusMutualHacker | LaunderNet | graphx | 5 | 0.800 | 0.400 | 0.533 | 5 | 1 |
| NexusMutualHacker | LaunderNet | dense | 1 | 1.000 | 0.100 | 0.182 | 5 | 4 |
| NexusMutualHacker | LaunderNet | maxflow_connected | 2 | 1.000 | 0.200 | 0.333 | 5 | 3 |
| NexusMutualHacker | LaunderNet | backward_added | 5 | 0.200 | 0.100 | 0.133 | 5 | 4 |
| NexusMutualHacker | LaunderNet | path_added | 4 | 0.000 | 0.000 | 0.000 | 5 | 5 |
| NexusMutualHacker | LaunderNet | final | 9 | 0.444 | 0.400 | 0.421 | 5 | 1 |
| VulcanForged | LaunderNet - SPD-GNN | graphx | 25 | 0.720 | 0.643 | 0.679 | 10 | 0 |
| VulcanForged | LaunderNet - SPD-GNN | dense | 2 | 1.000 | 0.071 | 0.133 | 10 | 16 |
| VulcanForged | LaunderNet - SPD-GNN | maxflow_connected | 6 | 1.000 | 0.214 | 0.353 | 10 | 12 |
| VulcanForged | LaunderNet - SPD-GNN | backward_added | 2 | 1.000 | 0.071 | 0.133 | 10 | 16 |
| VulcanForged | LaunderNet - SPD-GNN | path_added | 0 | N/A | 0.000 | N/A | 10 | 18 |
| VulcanForged | LaunderNet - SPD-GNN | final | 25 | 0.720 | 0.643 | 0.679 | 10 | 0 |
| VulcanForged | LaunderNet | graphx | 8 | 0.875 | 0.250 | 0.389 | 10 | 11 |
| VulcanForged | LaunderNet | dense | 8 | 0.875 | 0.250 | 0.389 | 10 | 11 |
| VulcanForged | LaunderNet | maxflow_connected | 7 | 1.000 | 0.250 | 0.400 | 10 | 11 |
| VulcanForged | LaunderNet | backward_added | 20 | 0.000 | 0.000 | 0.000 | 10 | 18 |
| VulcanForged | LaunderNet | path_added | 20 | 0.000 | 0.000 | 0.000 | 10 | 18 |
| VulcanForged | LaunderNet | final | 28 | 0.250 | 0.250 | 0.250 | 10 | 11 |
| FakeMetadiumPresale | LaunderNet - SPD-GNN | graphx | 1 | 1.000 | 0.000 | 0.001 | 3,141 | 1 |
| FakeMetadiumPresale | LaunderNet - SPD-GNN | dense | 1 | 1.000 | 0.000 | 0.001 | 3,141 | 1 |
| FakeMetadiumPresale | LaunderNet - SPD-GNN | maxflow_connected | 1 | 1.000 | 0.000 | 0.001 | 3,141 | 1 |
| FakeMetadiumPresale | LaunderNet - SPD-GNN | backward_added | 95 | 0.000 | 0.000 | 0.000 | 3,141 | 2 |
| FakeMetadiumPresale | LaunderNet - SPD-GNN | path_added | 95 | 0.000 | 0.000 | 0.000 | 3,141 | 2 |
| FakeMetadiumPresale | LaunderNet - SPD-GNN | final | 96 | 0.010 | 0.000 | 0.001 | 3,141 | 1 |
| FakeMetadiumPresale | LaunderNet | graphx | 1 | 1.000 | 0.000 | 0.001 | 3,141 | 1 |
| FakeMetadiumPresale | LaunderNet | dense | 1 | 1.000 | 0.000 | 0.001 | 3,141 | 1 |
| FakeMetadiumPresale | LaunderNet | maxflow_connected | 1 | 1.000 | 0.000 | 0.001 | 3,141 | 1 |
| FakeMetadiumPresale | LaunderNet | backward_added | 95 | 0.000 | 0.000 | 0.000 | 3,141 | 2 |
| FakeMetadiumPresale | LaunderNet | path_added | 95 | 0.000 | 0.000 | 0.000 | 3,141 | 2 |
| FakeMetadiumPresale | LaunderNet | final | 96 | 0.010 | 0.000 | 0.001 | 3,141 | 1 |
| PlusTokenPonzi | LaunderNet - SPD-GNN | graphx | 3,667 | 0.002 | 0.000 | 0.001 | 31,999 | 9 |
| PlusTokenPonzi | LaunderNet - SPD-GNN | dense | 6 | 0.000 | 0.000 | 0.000 | 31,999 | 18 |
| PlusTokenPonzi | LaunderNet - SPD-GNN | maxflow_connected | 0 | N/A | 0.000 | N/A | 31,999 | 18 |
| PlusTokenPonzi | LaunderNet - SPD-GNN | backward_added | 586 | 0.000 | 0.000 | 0.000 | 31,999 | 18 |
| PlusTokenPonzi | LaunderNet - SPD-GNN | path_added | 428 | 0.000 | 0.000 | 0.000 | 31,999 | 18 |
| PlusTokenPonzi | LaunderNet - SPD-GNN | final | 4,095 | 0.002 | 0.000 | 0.000 | 31,999 | 9 |
| PlusTokenPonzi | LaunderNet | graphx | 3,614 | 0.002 | 0.000 | 0.001 | 31,999 | 9 |
| PlusTokenPonzi | LaunderNet | dense | 6 | 0.000 | 0.000 | 0.000 | 31,999 | 18 |
| PlusTokenPonzi | LaunderNet | maxflow_connected | 0 | N/A | 0.000 | N/A | 31,999 | 18 |
| PlusTokenPonzi | LaunderNet | backward_added | 585 | 0.000 | 0.000 | 0.000 | 31,999 | 18 |
| PlusTokenPonzi | LaunderNet | path_added | 428 | 0.000 | 0.000 | 0.000 | 31,999 | 18 |
| PlusTokenPonzi | LaunderNet | final | 4,042 | 0.002 | 0.000 | 0.000 | 31,999 | 9 |
| UpbitHack | LaunderNet - SPD-GNN | graphx | 10 | 1.000 | 0.001 | 0.001 | 19,752 | 4 |
| UpbitHack | LaunderNet - SPD-GNN | dense | 8 | 1.000 | 0.000 | 0.001 | 19,752 | 6 |
| UpbitHack | LaunderNet - SPD-GNN | maxflow_connected | 8 | 1.000 | 0.000 | 0.001 | 19,752 | 6 |
| UpbitHack | LaunderNet - SPD-GNN | backward_added | 25 | 0.040 | 0.000 | 0.000 | 19,752 | 13 |
| UpbitHack | LaunderNet - SPD-GNN | path_added | 25 | 0.040 | 0.000 | 0.000 | 19,752 | 13 |
| UpbitHack | LaunderNet - SPD-GNN | final | 35 | 0.314 | 0.001 | 0.001 | 19,752 | 3 |
| UpbitHack | LaunderNet | graphx | 10 | 1.000 | 0.001 | 0.001 | 19,752 | 4 |
| UpbitHack | LaunderNet | dense | 8 | 1.000 | 0.000 | 0.001 | 19,752 | 6 |
| UpbitHack | LaunderNet | maxflow_connected | 8 | 1.000 | 0.000 | 0.001 | 19,752 | 6 |
| UpbitHack | LaunderNet | backward_added | 25 | 0.040 | 0.000 | 0.000 | 19,752 | 13 |
| UpbitHack | LaunderNet | path_added | 25 | 0.040 | 0.000 | 0.000 | 19,752 | 13 |
| UpbitHack | LaunderNet | final | 35 | 0.314 | 0.001 | 0.001 | 19,752 | 3 |
| BybitExploiter | LaunderNet - SPD-GNN | graphx | 26,008 | 0.202 | 0.272 | 0.232 | 10,164 | 3,922 |
| BybitExploiter | LaunderNet - SPD-GNN | dense | 5 | 0.400 | 0.000 | 0.000 | 10,164 | 9,179 |
| BybitExploiter | LaunderNet - SPD-GNN | maxflow_connected | 3 | 1.000 | 0.000 | 0.000 | 10,164 | 9,178 |
| BybitExploiter | LaunderNet - SPD-GNN | backward_added | 9 | 0.222 | 0.000 | 0.000 | 10,164 | 9,179 |
| BybitExploiter | LaunderNet - SPD-GNN | path_added | 5 | 0.000 | 0.000 | 0.000 | 10,164 | 9,181 |
| BybitExploiter | LaunderNet - SPD-GNN | final | 26,013 | 0.202 | 0.272 | 0.232 | 10,164 | 3,922 |
| BybitExploiter | LaunderNet | graphx | 25,567 | 0.206 | 0.272 | 0.234 | 10,164 | 3,923 |
| BybitExploiter | LaunderNet | dense | 5 | 0.400 | 0.000 | 0.000 | 10,164 | 9,179 |
| BybitExploiter | LaunderNet | maxflow_connected | 3 | 1.000 | 0.000 | 0.000 | 10,164 | 9,178 |
| BybitExploiter | LaunderNet | backward_added | 9 | 0.222 | 0.000 | 0.000 | 10,164 | 9,179 |
| BybitExploiter | LaunderNet | path_added | 5 | 0.000 | 0.000 | 0.000 | 10,164 | 9,181 |
| BybitExploiter | LaunderNet | final | 25,572 | 0.206 | 0.272 | 0.234 | 10,164 | 3,923 |

## 7–9. Method comparison (precision, recall, F1, MCR)
| case | method | ml_addresses | ml_transactions | sp_addresses | labeled_sp | precision | recall_end_to_end | recall_available | f1 | mcr | mcr_seed_scope | expansion_rate_verified | runtime_seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| AscendEXHacker | ETTracker | 3 | 232 | 102.000 | 101.000 | 1.000 | 0.041 | 0.143 | 0.078 | N/A | 0.001 | N/A | 0.013 |
| AscendEXHacker | UMDG | 24 | 484 | 152.000 | 152.000 | 0.833 | 0.270 | 0.952 | 0.408 | N/A | 1.000 | N/A | 13.481 |
| AscendEXHacker | GraphX | 3 | 232 | 102.000 | 101.000 | 1.000 | 0.041 | 0.143 | 0.078 | N/A | 0.001 | N/A | 0.010 |
| AscendEXHacker | LaunderNet - SPD-GNN | 28 | 492 | 152.000 | 152.000 | 0.714 | 0.270 | 0.952 | 0.392 | N/A | 1.000 | N/A | 0.407 |
| AscendEXHacker | LaunderNet | 8 | 241 | 102.000 | 101.000 | 0.500 | 0.054 | 0.190 | 0.098 | N/A | 0.041 | N/A | 0.203 |
| AscendEXHacker | DenseFlow | 31 | 2,306 | N/A | N/A | 0.032 | 0.014 | 0.048 | 0.019 | N/A | 0.000 | N/A | 0.201 |
| AscendEXHacker | DenseFlow+ | 31 | 2,306 | N/A | N/A | 0.032 | 0.014 | 0.048 | 0.019 | N/A | 0.000 | N/A | 0.162 |
| BitmartHack | ETTracker | 1 | 200 | 108.000 | 106.000 | 1.000 | 0.167 | 0.200 | 0.286 | N/A | 0.000 | N/A | 0.027 |
| BitmartHack | UMDG | 6 | 539 | 120.000 | 119.000 | 0.500 | 0.500 | 0.600 | 0.500 | N/A | 0.995 | N/A | 0.051 |
| BitmartHack | GraphX | 1 | 200 | 108.000 | 106.000 | 1.000 | 0.167 | 0.200 | 0.286 | N/A | 0.000 | N/A | 0.024 |
| BitmartHack | LaunderNet - SPD-GNN | 129 | 1,753 | 199.000 | 199.000 | 0.039 | 0.833 | 1.000 | 0.074 | N/A | 0.995 | N/A | 1.180 |
| BitmartHack | LaunderNet | 189 | 602 | 108.000 | 106.000 | 0.021 | 0.667 | 0.800 | 0.041 | N/A | 0.000 | N/A | 2.374 |
| BitmartHack | DenseFlow | 72 | 7,366 | N/A | N/A | 0.028 | 0.333 | 0.400 | 0.051 | N/A | 1.000 | N/A | 1.024 |
| BitmartHack | DenseFlow+ | 72 | 7,366 | N/A | N/A | 0.028 | 0.333 | 0.400 | 0.051 | N/A | 1.000 | N/A | 1.084 |
| BybitExploiter | ETTracker | 100,126 | 200,497 | 682.000 | 112.000 | 0.049 | 0.255 | 0.537 | 0.082 | N/A | 1.000 | N/A | 12.638 |
| BybitExploiter | UMDG | 100,398 | 221,631 | 409.000 | 112.000 | 0.049 | 0.255 | 0.537 | 0.082 | N/A | 1.000 | N/A | 13.026 |
| BybitExploiter | GraphX | 25,567 | 56,054 | 348.000 | 190.000 | 0.206 | 0.272 | 0.573 | 0.234 | N/A | 1.000 | N/A | 24.101 |
| BybitExploiter | LaunderNet - SPD-GNN | 26,013 | 78,983 | 196.000 | 196.000 | 0.202 | 0.272 | 0.573 | 0.232 | N/A | 1.000 | N/A | 154.930 |
| BybitExploiter | LaunderNet | 25,572 | 56,124 | 348.000 | 190.000 | 0.206 | 0.272 | 0.573 | 0.234 | N/A | 1.000 | N/A | 155.197 |
| BybitExploiter | DenseFlow | 27,028 | 928,938 | N/A | N/A | 0.072 | 0.100 | 0.211 | 0.084 | N/A | 1.000 | N/A | 409.586 |
| BybitExploiter | DenseFlow+ | 27,028 | 928,938 | N/A | N/A | 0.072 | 0.100 | 0.211 | 0.084 | N/A | 1.000 | N/A | 436.269 |
| CreamFinance | ETTracker | 3 | 135 | 25.000 | 25.000 | 1.000 | 0.086 | 1.000 | 0.158 | N/A | 0.105 | N/A | 0.006 |
| CreamFinance | UMDG | 3 | 135 | 25.000 | 25.000 | 1.000 | 0.086 | 1.000 | 0.158 | N/A | 0.105 | N/A | 0.006 |
| CreamFinance | GraphX | 3 | 135 | 25.000 | 25.000 | 1.000 | 0.086 | 1.000 | 0.158 | N/A | 0.105 | N/A | 0.004 |
| CreamFinance | LaunderNet - SPD-GNN | 230 | 640 | 25.000 | 25.000 | 0.013 | 0.086 | 1.000 | 0.023 | N/A | 0.105 | N/A | 0.186 |
| CreamFinance | LaunderNet | 230 | 640 | 25.000 | 25.000 | 0.013 | 0.086 | 1.000 | 0.023 | N/A | 0.105 | N/A | 0.182 |
| CreamFinance | DenseFlow | 13 | 2,048 | N/A | N/A | 0.000 | 0.000 | 0.000 | 0.000 | N/A | 0.000 | N/A | 0.145 |
| CreamFinance | DenseFlow+ | 13 | 2,048 | N/A | N/A | 0.000 | 0.000 | 0.000 | 0.000 | N/A | 0.000 | N/A | 0.153 |
| EasyfiHacker | ETTracker | 2,438 | 5,628 | 1,483 | 1,472 | 0.026 | 0.034 | 0.692 | 0.029 | N/A | 0.993 | N/A | 0.716 |
| EasyfiHacker | UMDG | 2,226 | 3,598 | 313.000 | 300.000 | 0.030 | 0.036 | 0.725 | 0.032 | N/A | 0.993 | N/A | 0.408 |
| EasyfiHacker | GraphX | 653 | 5,610 | 1,483 | 1,472 | 0.096 | 0.034 | 0.692 | 0.050 | N/A | 0.993 | N/A | 0.556 |
| EasyfiHacker | LaunderNet - SPD-GNN | 3,854 | 16,107 | 1,712 | 1,712 | 0.018 | 0.037 | 0.758 | 0.024 | N/A | 0.993 | N/A | 23.628 |
| EasyfiHacker | LaunderNet | 728 | 9,674 | 1,483 | 1,472 | 0.087 | 0.034 | 0.692 | 0.049 | N/A | 0.993 | N/A | 9.174 |
| EasyfiHacker | DenseFlow | 76 | 54,808 | N/A | N/A | 0.053 | 0.002 | 0.044 | 0.004 | N/A | 0.992 | N/A | 7.735 |
| EasyfiHacker | DenseFlow+ | 76 | 54,808 | N/A | N/A | 0.053 | 0.002 | 0.044 | 0.004 | N/A | 0.992 | N/A | 7.992 |
| FakeMetadiumPresale | ETTracker | 1 | 1 | 0.000 | 0.000 | 1.000 | 0.000 | 0.500 | 0.001 | N/A | 0.000 | N/A | 0.003 |
| FakeMetadiumPresale | UMDG | 1 | 1 | 0.000 | 0.000 | 1.000 | 0.000 | 0.500 | 0.001 | N/A | 0.000 | N/A | 0.003 |
| FakeMetadiumPresale | GraphX | 1 | 1 | 0.000 | 0.000 | 1.000 | 0.000 | 0.500 | 0.001 | N/A | 0.000 | N/A | 0.000 |
| FakeMetadiumPresale | LaunderNet - SPD-GNN | 96 | 1,128 | 0.000 | 0.000 | 0.010 | 0.000 | 0.500 | 0.001 | N/A | 0.056 | N/A | 0.122 |
| FakeMetadiumPresale | LaunderNet | 96 | 1,128 | 0.000 | 0.000 | 0.010 | 0.000 | 0.500 | 0.001 | N/A | 0.056 | N/A | 0.122 |
| FakeMetadiumPresale | DenseFlow | 635 | 2,014 | N/A | N/A | 0.003 | 0.001 | 1.000 | 0.001 | N/A | 1.000 | N/A | 0.866 |
| FakeMetadiumPresale | DenseFlow+ | 635 | 2,014 | N/A | N/A | 0.003 | 0.001 | 1.000 | 0.001 | N/A | 1.000 | N/A | 0.913 |
| HarvestFinance | ETTracker | 9,863 | 112 | 5.000 | 5.000 | 0.001 | 0.370 | 0.833 | 0.002 | N/A | 1.000 | N/A | 1.167 |
| HarvestFinance | UMDG | 9,863 | 112 | 5.000 | 5.000 | 0.001 | 0.370 | 0.833 | 0.002 | N/A | 1.000 | N/A | 1.163 |
| HarvestFinance | GraphX | 2,691 | 112 | 5.000 | 5.000 | 0.004 | 0.370 | 0.833 | 0.007 | N/A | 1.000 | N/A | 0.976 |
| HarvestFinance | LaunderNet - SPD-GNN | 2,691 | 112 | 5.000 | 5.000 | 0.004 | 0.370 | 0.833 | 0.007 | N/A | 1.000 | N/A | 6.649 |
| HarvestFinance | LaunderNet | 2,691 | 112 | 5.000 | 5.000 | 0.004 | 0.370 | 0.833 | 0.007 | N/A | 1.000 | N/A | 6.735 |
| HarvestFinance | DenseFlow | 2 | 51 | N/A | N/A | 1.000 | 0.074 | 0.167 | 0.138 | N/A | 0.000 | N/A | 0.038 |
| HarvestFinance | DenseFlow+ | 2 | 51 | N/A | N/A | 1.000 | 0.074 | 0.167 | 0.138 | N/A | 0.000 | N/A | 0.044 |
| NexusMutualHacker | ETTracker | 5 | 64 | 21.000 | 21.000 | 0.800 | 0.400 | 0.800 | 0.533 | N/A | 0.004 | N/A | 0.083 |
| NexusMutualHacker | UMDG | 4 | 63 | 22.000 | 21.000 | 1.000 | 0.400 | 0.800 | 0.571 | N/A | 0.004 | N/A | 0.009 |
| NexusMutualHacker | GraphX | 5 | 64 | 21.000 | 21.000 | 0.800 | 0.400 | 0.800 | 0.533 | N/A | 0.004 | N/A | 0.007 |
| NexusMutualHacker | LaunderNet - SPD-GNN | 9 | 69 | 21.000 | 21.000 | 0.444 | 0.400 | 0.800 | 0.421 | N/A | 0.004 | N/A | 0.484 |
| NexusMutualHacker | LaunderNet | 9 | 69 | 21.000 | 21.000 | 0.444 | 0.400 | 0.800 | 0.421 | N/A | 0.004 | N/A | 0.466 |
| NexusMutualHacker | DenseFlow | 14 | 4,425 | N/A | N/A | 0.214 | 0.300 | 0.600 | 0.250 | N/A | 0.996 | N/A | 0.186 |
| NexusMutualHacker | DenseFlow+ | 14 | 4,425 | N/A | N/A | 0.214 | 0.300 | 0.600 | 0.250 | N/A | 0.996 | N/A | 0.189 |
| PlusTokenPonzi | ETTracker | 7,438 | 61,759 | 113.000 | 112.000 | 0.001 | 0.000 | 0.500 | 0.000 | N/A | 1.000 | N/A | 1.994 |
| PlusTokenPonzi | UMDG | 2,201 | 3,591 | 72.000 | 61.000 | 0.003 | 0.000 | 0.389 | 0.000 | N/A | 1.000 | N/A | 0.223 |
| PlusTokenPonzi | GraphX | 3,614 | 61,735 | 113.000 | 112.000 | 0.002 | 0.000 | 0.500 | 0.001 | N/A | 1.000 | N/A | 2.094 |
| PlusTokenPonzi | LaunderNet - SPD-GNN | 4,095 | 69,595 | 115.000 | 115.000 | 0.002 | 0.000 | 0.500 | 0.000 | N/A | 1.000 | N/A | 11.734 |
| PlusTokenPonzi | LaunderNet | 4,042 | 69,428 | 113.000 | 112.000 | 0.002 | 0.000 | 0.500 | 0.000 | N/A | 1.000 | N/A | 11.860 |
| PlusTokenPonzi | DenseFlow | 18 | 13,609 | N/A | N/A | 0.000 | 0.000 | 0.000 | 0.000 | N/A | 0.000 | N/A | 2.661 |
| PlusTokenPonzi | DenseFlow+ | 17 | 13,589 | N/A | N/A | 0.000 | 0.000 | 0.000 | 0.000 | N/A | 0.000 | N/A | 2.702 |
| UpbitHack | ETTracker | 10 | 39 | 0.000 | 0.000 | 1.000 | 0.001 | 0.714 | 0.001 | N/A | 1.000 | N/A | 0.004 |
| UpbitHack | UMDG | 10 | 39 | 0.000 | 0.000 | 1.000 | 0.001 | 0.714 | 0.001 | N/A | 1.000 | N/A | 0.005 |
| UpbitHack | GraphX | 10 | 39 | 0.000 | 0.000 | 1.000 | 0.001 | 0.714 | 0.001 | N/A | 1.000 | N/A | 0.002 |
| UpbitHack | LaunderNet - SPD-GNN | 35 | 87 | 0.000 | 0.000 | 0.314 | 0.001 | 0.786 | 0.001 | N/A | 1.000 | N/A | 0.064 |
| UpbitHack | LaunderNet | 35 | 87 | 0.000 | 0.000 | 0.314 | 0.001 | 0.786 | 0.001 | N/A | 1.000 | N/A | 0.064 |
| UpbitHack | DenseFlow | 48 | 109 | N/A | N/A | 0.292 | 0.001 | 1.000 | 0.001 | N/A | 1.000 | N/A | 0.058 |
| UpbitHack | DenseFlow+ | 48 | 109 | N/A | N/A | 0.292 | 0.001 | 1.000 | 0.001 | N/A | 1.000 | N/A | 0.077 |
| VulcanForged | ETTracker | 8 | 136 | 14.000 | 12.000 | 0.875 | 0.250 | 0.389 | 0.389 | N/A | 1.000 | N/A | 0.010 |
| VulcanForged | UMDG | 25 | 809 | 22.000 | 22.000 | 0.720 | 0.643 | 1.000 | 0.679 | N/A | 1.000 | N/A | 0.058 |
| VulcanForged | GraphX | 8 | 136 | 14.000 | 12.000 | 0.875 | 0.250 | 0.389 | 0.389 | N/A | 1.000 | N/A | 0.009 |
| VulcanForged | LaunderNet - SPD-GNN | 25 | 809 | 22.000 | 22.000 | 0.720 | 0.643 | 1.000 | 0.679 | N/A | 1.000 | N/A | 0.553 |
| VulcanForged | LaunderNet | 28 | 1,354 | 14.000 | 12.000 | 0.250 | 0.250 | 0.389 | 0.250 | N/A | 1.000 | N/A | 0.404 |
| VulcanForged | DenseFlow | 4 | 1,412 | N/A | N/A | 0.000 | 0.000 | 0.000 | 0.000 | N/A | 0.000 | N/A | 0.148 |
| VulcanForged | DenseFlow+ | 4 | 1,412 | N/A | N/A | 0.000 | 0.000 | 0.000 | 0.000 | N/A | 0.000 | N/A | 0.157 |

**Averages.** Macro = mean of per-case values over the cases where the metric is defined (`n_*` columns); micro = recomputed from pooled TP/FP/FN, and pooled ETH amounts for MCR.

| method | cases | macro_precision | n_precision | macro_recall_end_to_end | n_recall_end_to_end | macro_f1 | n_f1 | macro_mcr | n_mcr | macro_mcr_seed_scope | n_mcr_seed_scope | micro_precision | micro_recall | micro_f1 | micro_mcr_seed_scope |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ETTracker | 11 | 0.614 | 11 | 0.146 | 11 | 0.142 | 11 | N/A | 0 | 0.555 | 11 | 0.042 | 0.066 | 0.051 | 0.980 |
| UMDG | 11 | 0.558 | 11 | 0.233 | 11 | 0.221 | 11 | N/A | 0 | 0.736 | 11 | 0.044 | 0.066 | 0.053 | 0.992 |
| GraphX | 11 | 0.635 | 11 | 0.147 | 11 | 0.158 | 11 | N/A | 0 | 0.555 | 11 | 0.165 | 0.070 | 0.099 | 0.980 |
| LaunderNet - SPD-GNN | 11 | 0.226 | 11 | 0.265 | 11 | 0.169 | 11 | N/A | 0 | 0.741 | 11 | 0.145 | 0.071 | 0.095 | 0.992 |
| LaunderNet | 11 | 0.168 | 11 | 0.194 | 11 | 0.102 | 11 | N/A | 0 | 0.564 | 11 | 0.160 | 0.070 | 0.098 | 0.980 |
| DenseFlow | 11 | 0.154 | 11 | 0.075 | 11 | 0.050 | 11 | N/A | 0 | 0.544 | 11 | 0.070 | 0.026 | 0.038 | 0.491 |
| DenseFlow+ | 11 | 0.154 | 11 | 0.075 | 11 | 0.050 | 11 | N/A | 0 | 0.544 | 11 | 0.070 | 0.026 | 0.038 | 0.491 |

**MCR accounting (Bug 3).** A_raw is the old numerator (ETH sent by the detected set, repeated flows included); A_unique is the seed-originated max flow into the set.

| case | method | A_raw_eth | A_unique_eth | A_seed_eth | A_stolen_eth | mcr | mcr_seed_scope |
|---|---|---|---|---|---|---|---|
| AscendEXHacker | ETTracker | 1,533 | 0.770 | 1,529 | N/A | N/A | 0.001 |
| AscendEXHacker | UMDG | 3,569 | 1,529 | 1,529 | N/A | N/A | 1.000 |
| AscendEXHacker | GraphX | 1,533 | 0.770 | 1,529 | N/A | N/A | 0.001 |
| AscendEXHacker | LaunderNet - SPD-GNN | 3,604 | 1,529 | 1,529 | N/A | N/A | 1.000 |
| AscendEXHacker | LaunderNet | 1,569 | 63.251 | 1,529 | N/A | N/A | 0.041 |
| AscendEXHacker | DenseFlow | 5,753 | 0.000 | 1,529 | N/A | N/A | 0.000 |
| AscendEXHacker | DenseFlow+ | 5,753 | 0.000 | 1,529 | N/A | N/A | 0.000 |
| BitmartHack | ETTracker | 18,185 | 0.000 | 18,185 | N/A | N/A | 0.000 |
| BitmartHack | UMDG | 39,355 | 18,085 | 18,185 | N/A | N/A | 0.995 |
| BitmartHack | GraphX | 18,185 | 0.000 | 18,185 | N/A | N/A | 0.000 |
| BitmartHack | LaunderNet - SPD-GNN | 52,846 | 18,085 | 18,185 | N/A | N/A | 0.995 |
| BitmartHack | LaunderNet | 18,234 | 0.200 | 18,185 | N/A | N/A | 0.000 |
| BitmartHack | DenseFlow | 352,894 | 18,185 | 18,185 | N/A | N/A | 1.000 |
| BitmartHack | DenseFlow+ | 352,894 | 18,185 | 18,185 | N/A | N/A | 1.000 |
| BybitExploiter | ETTracker | 1,079,125 | 400,001 | 400,001 | N/A | N/A | 1.000 |
| BybitExploiter | UMDG | 1,079,125 | 400,001 | 400,001 | N/A | N/A | 1.000 |
| BybitExploiter | GraphX | 1,079,118 | 400,001 | 400,001 | N/A | N/A | 1.000 |
| BybitExploiter | LaunderNet - SPD-GNN | 1,079,118 | 400,001 | 400,001 | N/A | N/A | 1.000 |
| BybitExploiter | LaunderNet | 1,079,118 | 400,001 | 400,001 | N/A | N/A | 1.000 |
| BybitExploiter | DenseFlow | 1,337,935 | 400,001 | 400,001 | N/A | N/A | 1.000 |
| BybitExploiter | DenseFlow+ | 1,337,935 | 400,001 | 400,001 | N/A | N/A | 1.000 |
| CreamFinance | ETTracker | 6,365 | 606.078 | 5,759 | N/A | N/A | 0.105 |
| CreamFinance | UMDG | 6,365 | 606.078 | 5,759 | N/A | N/A | 0.105 |
| CreamFinance | GraphX | 6,365 | 606.078 | 5,759 | N/A | N/A | 0.105 |
| CreamFinance | LaunderNet - SPD-GNN | 7,610 | 606.084 | 5,759 | N/A | N/A | 0.105 |
| CreamFinance | LaunderNet | 7,610 | 606.084 | 5,759 | N/A | N/A | 0.105 |
| CreamFinance | DenseFlow | 33,325 | 0.000 | 5,759 | N/A | N/A | 0.000 |
| CreamFinance | DenseFlow+ | 33,325 | 0.000 | 5,759 | N/A | N/A | 0.000 |
| EasyfiHacker | ETTracker | 10,962 | 710.921 | 715.778 | N/A | N/A | 0.993 |
| EasyfiHacker | UMDG | 6,664 | 710.921 | 715.778 | N/A | N/A | 0.993 |
| EasyfiHacker | GraphX | 10,961 | 710.921 | 715.778 | N/A | N/A | 0.993 |
| EasyfiHacker | LaunderNet - SPD-GNN | 23,478 | 710.921 | 715.778 | N/A | N/A | 0.993 |
| EasyfiHacker | LaunderNet | 24,607 | 710.921 | 715.778 | N/A | N/A | 0.993 |
| EasyfiHacker | DenseFlow | 10,294,632 | 710.401 | 715.778 | N/A | N/A | 0.992 |
| EasyfiHacker | DenseFlow+ | 10,294,632 | 710.401 | 715.778 | N/A | N/A | 0.992 |
| FakeMetadiumPresale | ETTracker | 9.000 | 0.000 | 9.000 | N/A | N/A | 0.000 |
| FakeMetadiumPresale | UMDG | 9.000 | 0.000 | 9.000 | N/A | N/A | 0.000 |
| FakeMetadiumPresale | GraphX | 9.000 | 0.000 | 9.000 | N/A | N/A | 0.000 |
| FakeMetadiumPresale | LaunderNet - SPD-GNN | 75,772 | 0.500 | 9.000 | N/A | N/A | 0.056 |
| FakeMetadiumPresale | LaunderNet | 75,772 | 0.500 | 9.000 | N/A | N/A | 0.056 |
| FakeMetadiumPresale | DenseFlow | 127,449 | 9.000 | 9.000 | N/A | N/A | 1.000 |
| FakeMetadiumPresale | DenseFlow+ | 127,449 | 9.000 | 9.000 | N/A | N/A | 1.000 |
| HarvestFinance | ETTracker | 271.430 | 110.167 | 110.167 | N/A | N/A | 1.000 |
| HarvestFinance | UMDG | 271.430 | 110.167 | 110.167 | N/A | N/A | 1.000 |
| HarvestFinance | GraphX | 271.430 | 110.167 | 110.167 | N/A | N/A | 1.000 |
| HarvestFinance | LaunderNet - SPD-GNN | 271.430 | 110.167 | 110.167 | N/A | N/A | 1.000 |
| HarvestFinance | LaunderNet | 271.430 | 110.167 | 110.167 | N/A | N/A | 1.000 |
| HarvestFinance | DenseFlow | 450.167 | 0.000 | 110.167 | N/A | N/A | 0.000 |
| HarvestFinance | DenseFlow+ | 450.167 | 0.000 | 110.167 | N/A | N/A | 0.000 |
| NexusMutualHacker | ETTracker | 6,552 | 27.809 | 6,516 | N/A | N/A | 0.004 |
| NexusMutualHacker | UMDG | 6,552 | 27.809 | 6,516 | N/A | N/A | 0.004 |
| NexusMutualHacker | GraphX | 6,552 | 27.809 | 6,516 | N/A | N/A | 0.004 |
| NexusMutualHacker | LaunderNet - SPD-GNN | 6,552 | 27.809 | 6,516 | N/A | N/A | 0.004 |
| NexusMutualHacker | LaunderNet | 6,552 | 27.809 | 6,516 | N/A | N/A | 0.004 |
| NexusMutualHacker | DenseFlow | 198,034 | 6,490 | 6,516 | N/A | N/A | 0.996 |
| NexusMutualHacker | DenseFlow+ | 198,034 | 6,490 | 6,516 | N/A | N/A | 0.996 |
| PlusTokenPonzi | ETTracker | 1,824,903 | 789,534 | 789,534 | N/A | N/A | 1.000 |
| PlusTokenPonzi | UMDG | 1,681,683 | 789,534 | 789,534 | N/A | N/A | 1.000 |
| PlusTokenPonzi | GraphX | 1,824,902 | 789,534 | 789,534 | N/A | N/A | 1.000 |
| PlusTokenPonzi | LaunderNet - SPD-GNN | 1,836,000 | 789,534 | 789,534 | N/A | N/A | 1.000 |
| PlusTokenPonzi | LaunderNet | 1,830,987 | 789,534 | 789,534 | N/A | N/A | 1.000 |
| PlusTokenPonzi | DenseFlow | 58,694 | 0.000 | 789,534 | N/A | N/A | 0.000 |
| PlusTokenPonzi | DenseFlow+ | 58,623 | 0.000 | 789,534 | N/A | N/A | 0.000 |
| UpbitHack | ETTracker | 684,600 | 342,300 | 342,300 | N/A | N/A | 1.000 |
| UpbitHack | UMDG | 684,600 | 342,300 | 342,300 | N/A | N/A | 1.000 |
| UpbitHack | GraphX | 684,600 | 342,300 | 342,300 | N/A | N/A | 1.000 |
| UpbitHack | LaunderNet - SPD-GNN | 684,600 | 342,300 | 342,300 | N/A | N/A | 1.000 |
| UpbitHack | LaunderNet | 684,600 | 342,300 | 342,300 | N/A | N/A | 1.000 |
| UpbitHack | DenseFlow | 684,600 | 342,300 | 342,300 | N/A | N/A | 1.000 |
| UpbitHack | DenseFlow+ | 684,600 | 342,300 | 342,300 | N/A | N/A | 1.000 |
| VulcanForged | ETTracker | 437.006 | 200.880 | 200.880 | N/A | N/A | 1.000 |
| VulcanForged | UMDG | 2,960 | 200.880 | 200.880 | N/A | N/A | 1.000 |
| VulcanForged | GraphX | 437.006 | 200.880 | 200.880 | N/A | N/A | 1.000 |
| VulcanForged | LaunderNet - SPD-GNN | 2,960 | 200.880 | 200.880 | N/A | N/A | 1.000 |
| VulcanForged | LaunderNet | 53,386 | 200.880 | 200.880 | N/A | N/A | 1.000 |
| VulcanForged | DenseFlow | 34,923 | 0.000 | 200.880 | N/A | N/A | 0.000 |
| VulcanForged | DenseFlow+ | 34,923 | 0.000 | 200.880 | N/A | N/A | 0.000 |

## 8. Ablation: LaunderNet without SPD-GNN
| case | method | ml_addresses | ml_transactions | sp_addresses | labeled_sp | precision | recall_end_to_end | f1 | mcr_seed_scope | runtime_seconds |
|---|---|---|---|---|---|---|---|---|---|---|
| AscendEXHacker | LaunderNet - SPD-GNN | 28 | 492 | 152.000 | 152.000 | 0.714 | 0.270 | 0.392 | 1.000 | 0.407 |
| AscendEXHacker | LaunderNet | 8 | 241 | 102.000 | 101.000 | 0.500 | 0.054 | 0.098 | 0.041 | 0.203 |
| BitmartHack | LaunderNet - SPD-GNN | 129 | 1,753 | 199.000 | 199.000 | 0.039 | 0.833 | 0.074 | 0.995 | 1.180 |
| BitmartHack | LaunderNet | 189 | 602 | 108.000 | 106.000 | 0.021 | 0.667 | 0.041 | 0.000 | 2.374 |
| BybitExploiter | LaunderNet - SPD-GNN | 26,013 | 78,983 | 196.000 | 196.000 | 0.202 | 0.272 | 0.232 | 1.000 | 154.930 |
| BybitExploiter | LaunderNet | 25,572 | 56,124 | 348.000 | 190.000 | 0.206 | 0.272 | 0.234 | 1.000 | 155.197 |
| CreamFinance | LaunderNet - SPD-GNN | 230 | 640 | 25.000 | 25.000 | 0.013 | 0.086 | 0.023 | 0.105 | 0.186 |
| CreamFinance | LaunderNet | 230 | 640 | 25.000 | 25.000 | 0.013 | 0.086 | 0.023 | 0.105 | 0.182 |
| EasyfiHacker | LaunderNet - SPD-GNN | 3,854 | 16,107 | 1,712 | 1,712 | 0.018 | 0.037 | 0.024 | 0.993 | 23.628 |
| EasyfiHacker | LaunderNet | 728 | 9,674 | 1,483 | 1,472 | 0.087 | 0.034 | 0.049 | 0.993 | 9.174 |
| FakeMetadiumPresale | LaunderNet - SPD-GNN | 96 | 1,128 | 0.000 | 0.000 | 0.010 | 0.000 | 0.001 | 0.056 | 0.122 |
| FakeMetadiumPresale | LaunderNet | 96 | 1,128 | 0.000 | 0.000 | 0.010 | 0.000 | 0.001 | 0.056 | 0.122 |
| HarvestFinance | LaunderNet - SPD-GNN | 2,691 | 112 | 5.000 | 5.000 | 0.004 | 0.370 | 0.007 | 1.000 | 6.649 |
| HarvestFinance | LaunderNet | 2,691 | 112 | 5.000 | 5.000 | 0.004 | 0.370 | 0.007 | 1.000 | 6.735 |
| NexusMutualHacker | LaunderNet - SPD-GNN | 9 | 69 | 21.000 | 21.000 | 0.444 | 0.400 | 0.421 | 0.004 | 0.484 |
| NexusMutualHacker | LaunderNet | 9 | 69 | 21.000 | 21.000 | 0.444 | 0.400 | 0.421 | 0.004 | 0.466 |
| PlusTokenPonzi | LaunderNet - SPD-GNN | 4,095 | 69,595 | 115.000 | 115.000 | 0.002 | 0.000 | 0.000 | 1.000 | 11.734 |
| PlusTokenPonzi | LaunderNet | 4,042 | 69,428 | 113.000 | 112.000 | 0.002 | 0.000 | 0.000 | 1.000 | 11.860 |
| UpbitHack | LaunderNet - SPD-GNN | 35 | 87 | 0.000 | 0.000 | 0.314 | 0.001 | 0.001 | 1.000 | 0.064 |
| UpbitHack | LaunderNet | 35 | 87 | 0.000 | 0.000 | 0.314 | 0.001 | 0.001 | 1.000 | 0.064 |
| VulcanForged | LaunderNet - SPD-GNN | 25 | 809 | 22.000 | 22.000 | 0.720 | 0.643 | 0.679 | 1.000 | 0.553 |
| VulcanForged | LaunderNet | 28 | 1,354 | 14.000 | 12.000 | 0.250 | 0.250 | 0.250 | 1.000 | 0.404 |

### Suspicion-dimension ablation (Experiment C)
| case | dimensions | n_dims | S_dense | g_best | dense_precision | dense_recall | final_addresses | final_precision | final_recall | final_f1 | range_violations |
|---|---|---|---|---|---|---|---|---|---|---|---|
| AscendEXHacker | alpha+beta+gamma | 3 | 5 | 0.577 | 1.000 | 0.014 | 8 | 0.500 | 0.054 | 0.098 | 0 |
| AscendEXHacker | alpha+beta | 2 | 5 | 16.776 | 1.000 | 0.014 | 8 | 0.500 | 0.054 | 0.098 | 0 |
| AscendEXHacker | alpha+gamma | 2 | 4 | 0.918 | 1.000 | 0.014 | 8 | 0.500 | 0.054 | 0.098 | 0 |
| AscendEXHacker | beta+gamma | 2 | 5 | 0.581 | 1.000 | 0.027 | 8 | 0.500 | 0.054 | 0.098 | 0 |
| AscendEXHacker | alpha | 1 | 4 | 27.286 | 1.000 | 0.014 | 8 | 0.500 | 0.054 | 0.098 | 0 |
| AscendEXHacker | beta | 1 | 5 | 16.913 | 1.000 | 0.027 | 8 | 0.500 | 0.054 | 0.098 | 0 |
| AscendEXHacker | gamma | 1 | 3 | 1.251 | 1.000 | 0.014 | 8 | 0.500 | 0.054 | 0.098 | 0 |
| BitmartHack | alpha+beta+gamma | 3 | 3 | 0.843 | 1.000 | 0.167 | 189 | 0.021 | 0.667 | 0.041 | 0 |
| BitmartHack | alpha+beta | 2 | 3 | 26.457 | 1.000 | 0.167 | 189 | 0.021 | 0.667 | 0.041 | 0 |
| BitmartHack | alpha+gamma | 2 | 2 | 1.362 | 1.000 | 0.167 | 155 | 0.006 | 0.167 | 0.012 | 0 |
| BitmartHack | beta+gamma | 2 | 5 | 1.471 | 1.000 | 0.167 | 196 | 0.020 | 0.667 | 0.040 | 0 |
| BitmartHack | alpha | 1 | 2 | 42.922 | 1.000 | 0.167 | 155 | 0.006 | 0.167 | 0.012 | 0 |
| BitmartHack | beta | 1 | 5 | 46.006 | 1.000 | 0.167 | 196 | 0.020 | 0.667 | 0.040 | 0 |
| BitmartHack | gamma | 1 | 3 | 2.949 | 1.000 | 0.167 | 162 | 0.006 | 0.167 | 0.012 | 0 |
| CreamFinance | alpha+beta+gamma | 3 | 29 | 0.067 | 1.000 | 0.086 | 230 | 0.013 | 0.086 | 0.023 | 0 |
| CreamFinance | alpha+beta | 2 | 29 | 1.981 | 1.000 | 0.086 | 230 | 0.013 | 0.086 | 0.023 | 0 |
| CreamFinance | alpha+gamma | 2 | 5 | 0.129 | N/A | 0.000 | 192 | 0.016 | 0.086 | 0.026 | 0 |
| CreamFinance | beta+gamma | 2 | 4 | 0.079 | 1.000 | 0.029 | 226 | 0.013 | 0.086 | 0.023 | 0 |
| CreamFinance | alpha | 1 | 5 | 4.119 | N/A | 0.000 | 192 | 0.016 | 0.086 | 0.026 | 0 |
| CreamFinance | beta | 1 | 4 | 2.336 | 1.000 | 0.029 | 226 | 0.013 | 0.086 | 0.023 | 0 |
| CreamFinance | gamma | 1 | 6 | 0.225 | 1.000 | 0.029 | 226 | 0.013 | 0.086 | 0.023 | 0 |
| EasyfiHacker | alpha+beta+gamma | 3 | 5 | 1.509 | 1.000 | 0.001 | 728 | 0.087 | 0.034 | 0.049 | 0 |
| EasyfiHacker | alpha+beta | 2 | 5 | 48.180 | 1.000 | 0.001 | 728 | 0.087 | 0.034 | 0.049 | 0 |
| EasyfiHacker | alpha+gamma | 2 | 24 | 2.633 | 0.500 | 0.001 | 1,087 | 0.060 | 0.035 | 0.044 | 0 |
| EasyfiHacker | beta+gamma | 2 | 10 | 2.166 | 1.000 | 0.001 | 813 | 0.077 | 0.034 | 0.047 | 0 |
| EasyfiHacker | alpha | 1 | 24 | 82.484 | 0.500 | 0.001 | 1,087 | 0.060 | 0.035 | 0.044 | 0 |
| EasyfiHacker | beta | 1 | 10 | 67.575 | 1.000 | 0.001 | 813 | 0.077 | 0.034 | 0.047 | 0 |
| EasyfiHacker | gamma | 1 | 10 | 6.240 | 1.000 | 0.001 | 902 | 0.071 | 0.034 | 0.046 | 0 |
| HarvestFinance | alpha+beta+gamma | 3 | 6 | 0.003 | 0.000 | 0.000 | 2,691 | 0.004 | 0.370 | 0.007 | 0 |
| HarvestFinance | alpha+beta | 2 | 6 | 0.094 | 0.000 | 0.000 | 2,691 | 0.004 | 0.370 | 0.007 | 0 |
| HarvestFinance | alpha+gamma | 2 | 6 | 0.094 | 0.000 | 0.000 | 2,691 | 0.004 | 0.370 | 0.007 | 0 |
| HarvestFinance | beta+gamma | 2 | 6 | 0.003 | 0.000 | 0.000 | 2,691 | 0.004 | 0.370 | 0.007 | 0 |
| HarvestFinance | alpha | 1 | 6 | 3.000 | 0.000 | 0.000 | 2,691 | 0.004 | 0.370 | 0.007 | 0 |
| HarvestFinance | beta | 1 | 6 | 0.094 | 0.000 | 0.000 | 2,691 | 0.004 | 0.370 | 0.007 | 0 |
| HarvestFinance | gamma | 1 | 6 | 0.094 | 0.000 | 0.000 | 2,691 | 0.004 | 0.370 | 0.007 | 0 |
| NexusMutualHacker | alpha+beta+gamma | 3 | 10 | 0.241 | 1.000 | 0.100 | 9 | 0.444 | 0.400 | 0.421 | 0 |
| NexusMutualHacker | alpha+beta | 2 | 10 | 7.134 | 1.000 | 0.100 | 9 | 0.444 | 0.400 | 0.421 | 0 |
| NexusMutualHacker | alpha+gamma | 2 | 18 | 0.274 | 1.000 | 0.100 | 65 | 0.062 | 0.400 | 0.107 | 0 |
| NexusMutualHacker | beta+gamma | 2 | 3 | 0.452 | 1.000 | 0.100 | 9 | 0.444 | 0.400 | 0.421 | 0 |
| NexusMutualHacker | alpha | 1 | 20 | 8.201 | 0.500 | 0.100 | 69 | 0.058 | 0.400 | 0.101 | 0 |
| NexusMutualHacker | beta | 1 | 3 | 13.333 | 1.000 | 0.100 | 9 | 0.444 | 0.400 | 0.421 | 0 |
| NexusMutualHacker | gamma | 1 | 3 | 0.452 | 1.000 | 0.100 | 9 | 0.444 | 0.400 | 0.421 | 0 |
| VulcanForged | alpha+beta+gamma | 3 | 25 | 0.303 | 0.875 | 0.250 | 28 | 0.250 | 0.250 | 0.250 | 0 |
| VulcanForged | alpha+beta | 2 | 25 | 9.285 | 0.875 | 0.250 | 28 | 0.250 | 0.250 | 0.250 | 0 |
| VulcanForged | alpha+gamma | 2 | 7 | 0.689 | 1.000 | 0.071 | 14 | 0.500 | 0.250 | 0.333 | 0 |
| VulcanForged | beta+gamma | 2 | 8 | 0.304 | 1.000 | 0.107 | 14 | 0.500 | 0.250 | 0.333 | 0 |
| VulcanForged | alpha | 1 | 7 | 21.366 | 1.000 | 0.071 | 14 | 0.500 | 0.250 | 0.333 | 0 |
| VulcanForged | beta | 1 | 25 | 9.285 | 0.875 | 0.250 | 28 | 0.250 | 0.250 | 0.250 | 0 |
| VulcanForged | gamma | 1 | 5 | 1.164 | 1.000 | 0.036 | 14 | 0.500 | 0.250 | 0.333 | 0 |
| FakeMetadiumPresale | alpha+beta+gamma | 3 | 2 | 0.001 | 1.000 | 0.000 | 96 | 0.010 | 0.000 | 0.001 | 0 |
| FakeMetadiumPresale | alpha+beta | 2 | 2 | 0.016 | 1.000 | 0.000 | 96 | 0.010 | 0.000 | 0.001 | 0 |
| FakeMetadiumPresale | alpha+gamma | 2 | 2 | 0.016 | 1.000 | 0.000 | 96 | 0.010 | 0.000 | 0.001 | 0 |
| FakeMetadiumPresale | beta+gamma | 2 | 2 | 0.001 | 1.000 | 0.000 | 96 | 0.010 | 0.000 | 0.001 | 0 |
| FakeMetadiumPresale | alpha | 1 | 2 | 0.500 | 1.000 | 0.000 | 96 | 0.010 | 0.000 | 0.001 | 0 |
| FakeMetadiumPresale | beta | 1 | 2 | 0.016 | 1.000 | 0.000 | 96 | 0.010 | 0.000 | 0.001 | 0 |
| FakeMetadiumPresale | gamma | 1 | 2 | 0.016 | 1.000 | 0.000 | 96 | 0.010 | 0.000 | 0.001 | 0 |
| PlusTokenPonzi | alpha+beta+gamma | 3 | 10 | 0.440 | 0.000 | 0.000 | 4,042 | 0.002 | 0.000 | 0.000 | 0 |
| PlusTokenPonzi | alpha+beta | 2 | 5 | 14.782 | 0.000 | 0.000 | 3,808 | 0.002 | 0.000 | 0.001 | 0 |
| PlusTokenPonzi | alpha+gamma | 2 | 318 | 4.357 | 0.000 | 0.000 | 5,061 | 0.002 | 0.000 | 0.001 | 0 |
| PlusTokenPonzi | beta+gamma | 2 | 9 | 1.773 | 0.000 | 0.000 | 4,042 | 0.002 | 0.000 | 0.000 | 0 |
| PlusTokenPonzi | alpha | 1 | 318 | 139.287 | 0.000 | 0.000 | 5,061 | 0.002 | 0.000 | 0.001 | 0 |
| PlusTokenPonzi | beta | 1 | 9 | 55.331 | 0.000 | 0.000 | 4,042 | 0.002 | 0.000 | 0.000 | 0 |
| PlusTokenPonzi | gamma | 1 | 124 | 5.712 | 0.000 | 0.000 | 4,462 | 0.002 | 0.000 | 0.001 | 0 |
| UpbitHack | alpha+beta+gamma | 3 | 8 | 0.129 | 1.000 | 0.000 | 35 | 0.314 | 0.001 | 0.001 | 0 |
| UpbitHack | alpha+beta | 2 | 8 | 3.750 | 1.000 | 0.000 | 35 | 0.314 | 0.001 | 0.001 | 0 |
| UpbitHack | alpha+gamma | 2 | 8 | 0.129 | 1.000 | 0.000 | 35 | 0.314 | 0.001 | 0.001 | 0 |
| UpbitHack | beta+gamma | 2 | 8 | 0.129 | 1.000 | 0.000 | 35 | 0.314 | 0.001 | 0.001 | 0 |
| UpbitHack | alpha | 1 | 8 | 3.750 | 1.000 | 0.000 | 35 | 0.314 | 0.001 | 0.001 | 0 |
| UpbitHack | beta | 1 | 8 | 3.750 | 1.000 | 0.000 | 35 | 0.314 | 0.001 | 0.001 | 0 |
| UpbitHack | gamma | 1 | 8 | 0.129 | 1.000 | 0.000 | 35 | 0.314 | 0.001 | 0.001 | 0 |
| BybitExploiter | alpha+beta+gamma | 3 | 6 | 0.201 | 0.400 | 0.000 | 25,572 | 0.206 | 0.272 | 0.234 | 0 |
| BybitExploiter | alpha+beta | 2 | 6 | 5.923 | 0.400 | 0.000 | 25,572 | 0.206 | 0.272 | 0.234 | 0 |
| BybitExploiter | alpha+gamma | 2 | 21 | 0.205 | 0.375 | 0.000 | 25,615 | 0.205 | 0.272 | 0.234 | 0 |
| BybitExploiter | beta+gamma | 2 | 6 | 0.216 | 0.400 | 0.000 | 25,572 | 0.206 | 0.272 | 0.234 | 0 |
| BybitExploiter | alpha | 1 | 21 | 6.363 | 0.375 | 0.000 | 25,615 | 0.205 | 0.272 | 0.234 | 0 |
| BybitExploiter | beta | 1 | 6 | 6.394 | 0.400 | 0.000 | 25,572 | 0.206 | 0.272 | 0.234 | 0 |
| BybitExploiter | gamma | 1 | 8 | 0.355 | 0.200 | 0.000 | 25,573 | 0.206 | 0.272 | 0.234 | 0 |

## 10. Independently verified expansion rate
Expansion is counted only against Reference B (independently verified, with provenance). Unverified differences from ETTracker are shown for context and are not discoveries.

| case | method | expansion_baseline | additional_vs_baseline | additional_in_reference_A | additional_verified | expansion_rate_verified | expansion_rate_unverified |
|---|---|---|---|---|---|---|---|
| AscendEXHacker | ETTracker | N/A | N/A | N/A | N/A | N/A | N/A |
| AscendEXHacker | UMDG | ETTracker | 21.000 | 17.000 | N/A | N/A | 7.000 |
| AscendEXHacker | GraphX | ETTracker | 0.000 | 0.000 | N/A | N/A | 0.000 |
| AscendEXHacker | LaunderNet - SPD-GNN | ETTracker | 25.000 | 17.000 | N/A | N/A | 8.333 |
| AscendEXHacker | LaunderNet | ETTracker | 5.000 | 1.000 | N/A | N/A | 1.667 |
| AscendEXHacker | DenseFlow | ETTracker | 31.000 | 1.000 | N/A | N/A | 10.333 |
| AscendEXHacker | DenseFlow+ | ETTracker | 31.000 | 1.000 | N/A | N/A | 10.333 |
| BitmartHack | ETTracker | N/A | N/A | N/A | N/A | N/A | N/A |
| BitmartHack | UMDG | ETTracker | 5.000 | 2.000 | N/A | N/A | 5.000 |
| BitmartHack | GraphX | ETTracker | 0.000 | 0.000 | N/A | N/A | 0.000 |
| BitmartHack | LaunderNet - SPD-GNN | ETTracker | 128.000 | 4.000 | N/A | N/A | 128.000 |
| BitmartHack | LaunderNet | ETTracker | 188.000 | 3.000 | N/A | N/A | 188.000 |
| BitmartHack | DenseFlow | ETTracker | 71.000 | 1.000 | N/A | N/A | 71.000 |
| BitmartHack | DenseFlow+ | ETTracker | 71.000 | 1.000 | N/A | N/A | 71.000 |
| BybitExploiter | ETTracker | N/A | N/A | N/A | N/A | N/A | N/A |
| BybitExploiter | UMDG | ETTracker | 448.000 | 1.000 | N/A | N/A | 0.004 |
| BybitExploiter | GraphX | ETTracker | 10,172 | 1,494 | N/A | N/A | 0.102 |
| BybitExploiter | LaunderNet - SPD-GNN | ETTracker | 10,618 | 1,495 | N/A | N/A | 0.106 |
| BybitExploiter | LaunderNet | ETTracker | 10,177 | 1,494 | N/A | N/A | 0.102 |
| BybitExploiter | DenseFlow | ETTracker | 19,775 | 811.000 | N/A | N/A | 0.198 |
| BybitExploiter | DenseFlow+ | ETTracker | 19,775 | 811.000 | N/A | N/A | 0.198 |
| CreamFinance | ETTracker | N/A | N/A | N/A | N/A | N/A | N/A |
| CreamFinance | UMDG | ETTracker | 0.000 | 0.000 | N/A | N/A | 0.000 |
| CreamFinance | GraphX | ETTracker | 0.000 | 0.000 | N/A | N/A | 0.000 |
| CreamFinance | LaunderNet - SPD-GNN | ETTracker | 227.000 | 0.000 | N/A | N/A | 75.667 |
| CreamFinance | LaunderNet | ETTracker | 227.000 | 0.000 | N/A | N/A | 75.667 |
| CreamFinance | DenseFlow | ETTracker | 13.000 | 0.000 | N/A | N/A | 4.333 |
| CreamFinance | DenseFlow+ | ETTracker | 13.000 | 0.000 | N/A | N/A | 4.333 |
| EasyfiHacker | ETTracker | N/A | N/A | N/A | N/A | N/A | N/A |
| EasyfiHacker | UMDG | ETTracker | 35.000 | 6.000 | N/A | N/A | 0.014 |
| EasyfiHacker | GraphX | ETTracker | 0.000 | 0.000 | N/A | N/A | 0.000 |
| EasyfiHacker | LaunderNet - SPD-GNN | ETTracker | 3,201 | 6.000 | N/A | N/A | 1.313 |
| EasyfiHacker | LaunderNet | ETTracker | 75.000 | 0.000 | N/A | N/A | 0.031 |
| EasyfiHacker | DenseFlow | ETTracker | 67.000 | 2.000 | N/A | N/A | 0.027 |
| EasyfiHacker | DenseFlow+ | ETTracker | 67.000 | 2.000 | N/A | N/A | 0.027 |
| FakeMetadiumPresale | ETTracker | N/A | N/A | N/A | N/A | N/A | N/A |
| FakeMetadiumPresale | UMDG | ETTracker | 0.000 | 0.000 | N/A | N/A | 0.000 |
| FakeMetadiumPresale | GraphX | ETTracker | 0.000 | 0.000 | N/A | N/A | 0.000 |
| FakeMetadiumPresale | LaunderNet - SPD-GNN | ETTracker | 95.000 | 0.000 | N/A | N/A | 95.000 |
| FakeMetadiumPresale | LaunderNet | ETTracker | 95.000 | 0.000 | N/A | N/A | 95.000 |
| FakeMetadiumPresale | DenseFlow | ETTracker | 634.000 | 1.000 | N/A | N/A | 634.000 |
| FakeMetadiumPresale | DenseFlow+ | ETTracker | 634.000 | 1.000 | N/A | N/A | 634.000 |
| HarvestFinance | ETTracker | N/A | N/A | N/A | N/A | N/A | N/A |
| HarvestFinance | UMDG | ETTracker | 0.000 | 0.000 | N/A | N/A | 0.000 |
| HarvestFinance | GraphX | ETTracker | 0.000 | 0.000 | N/A | N/A | 0.000 |
| HarvestFinance | LaunderNet - SPD-GNN | ETTracker | 0.000 | 0.000 | N/A | N/A | 0.000 |
| HarvestFinance | LaunderNet | ETTracker | 0.000 | 0.000 | N/A | N/A | 0.000 |
| HarvestFinance | DenseFlow | ETTracker | 1.000 | 1.000 | N/A | N/A | 0.000 |
| HarvestFinance | DenseFlow+ | ETTracker | 1.000 | 1.000 | N/A | N/A | 0.000 |
| NexusMutualHacker | ETTracker | N/A | N/A | N/A | N/A | N/A | N/A |
| NexusMutualHacker | UMDG | ETTracker | 0.000 | 0.000 | N/A | N/A | 0.000 |
| NexusMutualHacker | GraphX | ETTracker | 0.000 | 0.000 | N/A | N/A | 0.000 |
| NexusMutualHacker | LaunderNet - SPD-GNN | ETTracker | 4.000 | 0.000 | N/A | N/A | 0.800 |
| NexusMutualHacker | LaunderNet | ETTracker | 4.000 | 0.000 | N/A | N/A | 0.800 |
| NexusMutualHacker | DenseFlow | ETTracker | 12.000 | 1.000 | N/A | N/A | 2.400 |
| NexusMutualHacker | DenseFlow+ | ETTracker | 12.000 | 1.000 | N/A | N/A | 2.400 |
| PlusTokenPonzi | ETTracker | N/A | N/A | N/A | N/A | N/A | N/A |
| PlusTokenPonzi | UMDG | ETTracker | 73.000 | 0.000 | N/A | N/A | 0.010 |
| PlusTokenPonzi | GraphX | ETTracker | 0.000 | 0.000 | N/A | N/A | 0.000 |
| PlusTokenPonzi | LaunderNet - SPD-GNN | ETTracker | 481.000 | 0.000 | N/A | N/A | 0.065 |
| PlusTokenPonzi | LaunderNet | ETTracker | 428.000 | 0.000 | N/A | N/A | 0.058 |
| PlusTokenPonzi | DenseFlow | ETTracker | 16.000 | 0.000 | N/A | N/A | 0.002 |
| PlusTokenPonzi | DenseFlow+ | ETTracker | 15.000 | 0.000 | N/A | N/A | 0.002 |
| UpbitHack | ETTracker | N/A | N/A | N/A | N/A | N/A | N/A |
| UpbitHack | UMDG | ETTracker | 0.000 | 0.000 | N/A | N/A | 0.000 |
| UpbitHack | GraphX | ETTracker | 0.000 | 0.000 | N/A | N/A | 0.000 |
| UpbitHack | LaunderNet - SPD-GNN | ETTracker | 25.000 | 1.000 | N/A | N/A | 2.500 |
| UpbitHack | LaunderNet | ETTracker | 25.000 | 1.000 | N/A | N/A | 2.500 |
| UpbitHack | DenseFlow | ETTracker | 38.000 | 4.000 | N/A | N/A | 3.800 |
| UpbitHack | DenseFlow+ | ETTracker | 38.000 | 4.000 | N/A | N/A | 3.800 |
| VulcanForged | ETTracker | N/A | N/A | N/A | N/A | N/A | N/A |
| VulcanForged | UMDG | ETTracker | 17.000 | 11.000 | N/A | N/A | 2.125 |
| VulcanForged | GraphX | ETTracker | 0.000 | 0.000 | N/A | N/A | 0.000 |
| VulcanForged | LaunderNet - SPD-GNN | ETTracker | 17.000 | 11.000 | N/A | N/A | 2.125 |
| VulcanForged | LaunderNet | ETTracker | 20.000 | 0.000 | N/A | N/A | 2.500 |
| VulcanForged | DenseFlow | ETTracker | 4.000 | 0.000 | N/A | N/A | 0.500 |
| VulcanForged | DenseFlow+ | ETTracker | 4.000 | 0.000 | N/A | N/A | 0.500 |

## 11. Runtime: UMDG vs GraphX (data acquisition separated)
| case | crawl_status | data_acquisition_s | umdg_s | umdg_nodes | umdg_edges | graphx_s | graphx_hash_grouping_s | graphx_nodes | graphx_edges | graphx_max_expanded_hop | graphx_max_node_hop |
|---|---|---|---|---|---|---|---|---|---|---|---|
| AscendEXHacker | COMPLETE | 379.4000 | 0.0202 | 180 | 718 | 0.0094 | 0.0025 | 108 | 277 | 1 | 2 |
| BitmartHack | COMPLETE | 423.9000 | 0.0413 | 132 | 1,832 | 0.0235 | 0.0061 | 115 | 880 | 0 | 1 |
| CreamFinance | COMPLETE | 534.1000 | 0.0029 | 30 | 105 | 0.0041 | 0.0010 | 30 | 105 | 1 | 2 |
| EasyfiHacker | COMPLETE | 22,738 | 0.2492 | 5,315 | 8,548 | 0.5207 | 0.1104 | 6,722 | 12,851 | 1 | 2 |
| HarvestFinance | COMPLETE | 4,992 | 0.6142 | 18,030 | 13,073 | 0.8976 | 0.1110 | 18,030 | 13,073 | 1 | 2 |
| NexusMutualHacker | COMPLETE | 10.9000 | 0.0051 | 31 | 228 | 0.0065 | 0.0019 | 31 | 228 | 1 | 2 |
| VulcanForged | COMPLETE | 7.9000 | 0.0482 | 50 | 2,263 | 0.0081 | 0.0023 | 25 | 298 | 1 | 2 |
| FakeMetadiumPresale | COMPLETE | 18.1000 | 0.0002 | 2 | 1 | 0.0004 | 0.0000 | 2 | 1 | 0 | 1 |
| PlusTokenPonzi | COMPLETE | 9,413 | 0.1101 | 4,070 | 2,781 | 2.0074 | 0.3784 | 13,586 | 57,650 | 1 | 2 |
| UpbitHack | COMPLETE | 23.7000 | 0.0015 | 10 | 34 | 0.0019 | 0.0006 | 10 | 34 | 1 | 2 |
| BybitExploiter | COMPLETE | 96,798 | 7.0500 | 161,819 | 153,801 | 23.2040 | 2.5676 | 240,382 | 321,000 | 1 | 2 |

Aggregate tracking time: UMDG 8.1429 s, GraphX 26.6836 s (same input data and machine).

## Before vs after
_No imported baseline. Run `python -m laundernet.cli import-baseline --source <zip or dir>`._

## 12. Case-by-case discussion
* **AscendEXHacker** — ETTracker F1 0.078 (P 1.000, R 0.041); GraphX F1 0.078 (P 1.000, R 0.041); LaunderNet F1 0.098 (P 0.500, R 0.054); DenseFlow+ F1 0.019 (P 0.032, R 0.014). Crawl status: COMPLETE.
* **BitmartHack** — ETTracker F1 0.286 (P 1.000, R 0.167); GraphX F1 0.286 (P 1.000, R 0.167); LaunderNet F1 0.041 (P 0.021, R 0.667); DenseFlow+ F1 0.051 (P 0.028, R 0.333). Crawl status: COMPLETE.
* **CreamFinance** — ETTracker F1 0.158 (P 1.000, R 0.086); GraphX F1 0.158 (P 1.000, R 0.086); LaunderNet F1 0.023 (P 0.013, R 0.086); DenseFlow+ F1 0.000 (P 0.000, R 0.000). Crawl status: COMPLETE.
* **EasyfiHacker** — ETTracker F1 0.029 (P 0.026, R 0.034); GraphX F1 0.050 (P 0.096, R 0.034); LaunderNet F1 0.049 (P 0.087, R 0.034); DenseFlow+ F1 0.004 (P 0.053, R 0.002). Crawl status: COMPLETE.
* **HarvestFinance** — ETTracker F1 0.002 (P 0.001, R 0.370); GraphX F1 0.007 (P 0.004, R 0.370); LaunderNet F1 0.007 (P 0.004, R 0.370); DenseFlow+ F1 0.138 (P 1.000, R 0.074). Crawl status: COMPLETE.
* **NexusMutualHacker** — ETTracker F1 0.533 (P 0.800, R 0.400); GraphX F1 0.533 (P 0.800, R 0.400); LaunderNet F1 0.421 (P 0.444, R 0.400); DenseFlow+ F1 0.250 (P 0.214, R 0.300). Crawl status: COMPLETE.
* **VulcanForged** — ETTracker F1 0.389 (P 0.875, R 0.250); GraphX F1 0.389 (P 0.875, R 0.250); LaunderNet F1 0.250 (P 0.250, R 0.250); DenseFlow+ F1 0.000 (P 0.000, R 0.000). Crawl status: COMPLETE.
* **FakeMetadiumPresale** — ETTracker F1 0.001 (P 1.000, R 0.000); GraphX F1 0.001 (P 1.000, R 0.000); LaunderNet F1 0.001 (P 0.010, R 0.000); DenseFlow+ F1 0.001 (P 0.003, R 0.001). Crawl status: COMPLETE.
* **PlusTokenPonzi** — ETTracker F1 0.000 (P 0.001, R 0.000); GraphX F1 0.001 (P 0.002, R 0.000); LaunderNet F1 0.000 (P 0.002, R 0.000); DenseFlow+ F1 0.000 (P 0.000, R 0.000). Crawl status: COMPLETE.
* **UpbitHack** — ETTracker F1 0.001 (P 1.000, R 0.001); GraphX F1 0.001 (P 1.000, R 0.001); LaunderNet F1 0.001 (P 0.314, R 0.001); DenseFlow+ F1 0.001 (P 0.292, R 0.001). Crawl status: COMPLETE.
* **BybitExploiter** — ETTracker F1 0.082 (P 0.049, R 0.255); GraphX F1 0.234 (P 0.206, R 0.272); LaunderNet F1 0.234 (P 0.206, R 0.272); DenseFlow+ F1 0.084 (P 0.072, R 0.100). Crawl status: COMPLETE.

## 13. Limitations and threats to validity
* Reference A is ETTracker's own published output; it is pseudo-ground truth and biased towards ETTracker.
* Without Reference B files, no independently verified expansion can be claimed.
* MCR requires a documented stolen ETH amount per case; token heists are outside the ETH flow scope.
* The experiment deliberately uses GraphX max_depth = 1; conclusions do not transfer to deeper tracking.
* DenseFlow/DenseFlow+ are re-implementations from the published equations on the shared dataset.
* Hypotheses are supported only where the tables above show it; this report makes no other claims.
