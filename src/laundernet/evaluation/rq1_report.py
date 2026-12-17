"""reports/rq1_experimental_evaluation.md — generated ONLY from result files.

No number in the report is typed by hand: every table is computed from the
per-case outputs of one run directory (and, for before/after, from the imported
baseline summary).  Missing inputs are reported as "not run" / "N/A".
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..utils.timing import read_json, write_json

METHOD_ORDER = ["ETTracker", "UMDG", "GraphX", "LaunderNet - SPD-GNN", "LaunderNet", "DenseFlow", "DenseFlow+"]


def _fmt(v: Any, nd: int = 3) -> str:
    if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
        return "N/A"
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "no"
    if isinstance(v, (int, np.integer)):
        return f"{int(v):,}"
    if isinstance(v, (float, np.floating)):
        if abs(v) >= 1000:
            return f"{v:,.0f}"
        return f"{v:.{nd}f}"
    return str(v)


def md_table(df: pd.DataFrame, nd: int = 3) -> str:
    if df is None or df.empty:
        return "_No data (stage not run)._\n"
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(_fmt(r[c], nd) for c in cols) + " |")
    return "\n".join(lines) + "\n"


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def macro_micro(ev: pd.DataFrame) -> pd.DataFrame:
    """Macro = mean of per-case values over the cases where the metric is defined (n shown);
    micro = metric recomputed from pooled TP/FP/FN (and pooled ETH amounts for MCR)."""
    rows = []
    for m in [x for x in METHOD_ORDER if x in set(ev["method"])]:
        d = ev[ev["method"] == m]
        tp, fp, fn = _num(d["tp"]).sum(), _num(d["fp"]).sum(), _num(d["fn"]).sum()
        p = tp / (tp + fp) if tp + fp else None
        r = tp / (tp + fn) if tp + fn else None
        f1 = 2 * p * r / (p + r) if p and r else (0.0 if p is not None and r is not None else None)
        row = {"method": m, "cases": len(d)}
        for k in ("precision", "recall_end_to_end", "f1", "mcr", "mcr_seed_scope"):
            v = _num(d[k]).dropna()
            row[f"macro_{k}"] = float(v.mean()) if len(v) else None
            row[f"n_{k}"] = int(len(v))
        row.update({"micro_precision": p, "micro_recall": r, "micro_f1": f1})
        den = _num(d["A_seed_eth"]).sum()
        row["micro_mcr_seed_scope"] = float(_num(d["A_unique_eth"]).sum() / den) if den > 0 else None
        rows.append(row)
    return pd.DataFrame(rows)


# Earlier (pre-correction) method labels -> corrected method names
BASELINE_METHOD_MAP = {"ETTracker": "UMDG", "LaunderNet-GraphX": "GraphX", "LaunderNet": "LaunderNet",
                       "DenseFlow": "DenseFlow", "DenseFlow+": "DenseFlow+"}
BASELINE_METHOD_NOTE = {
    "ETTracker": "was UMDG with `use_spd_gnn: false` (ETTracker w/o SPD-GNN) -> corrected `UMDG`; "
                 "corrected `ETTracker` adds SPD-GNN and has no earlier counterpart",
    "LaunderNet-GraphX": "same stage; now with the fan-out filter and LOCO SPD-GNN predictions",
    "LaunderNet": "was the dense-subgraph S* only; now GraphX ∪ max-flow/backward-search additions",
    "DenseFlow": "same method; suspicion terms now bounded",
    "DenseFlow+": "now runs TxSpike + Gini weighting (earlier it shared DenseFlow's burst routine)",
}


def build_report(run_root: Path, project_root: Path, cases: list[str], baseline_summary: Path | None = None) -> Path:
    ev_frames, st_frames, ab_frames, fan_frames, sens_frames = [], [], [], [], []
    runtime_rows, dense_rows, diag_rows, book_rows, gt_rows, fan_rows, funnel_rows = [], [], [], [], [], [], []
    for c in cases:
        e = run_root / "evaluation" / c
        for name, lst in (("evaluation.csv", ev_frames), ("stage_evaluation.csv", st_frames),
                          ("ablation.csv", ab_frames), ("fanout_sensitivity.csv", sens_frames)):
            if (e / name).exists():
                lst.append(pd.read_csv(e / name))
        evj = read_json(e / "evaluation.json") or {}
        if evj.get("bookkeeping"):
            book_rows.append({"case": c, **evj["bookkeeping"]})
        gta = read_json(e / "ground_truth_audit.json") or {}
        if gta:
            gt_rows.append({"case": c, "ref_A_source": gta.get("reference_A", {}).get("source"),
                            "ref_A_addresses": gta.get("reference_A", {}).get("addresses"),
                            "ref_A_invalid": gta.get("reference_A", {}).get("invalid"),
                            "ref_A_duplicates": gta.get("reference_A", {}).get("duplicates"),
                            "ref_A_in_input": gta.get("reference_A_in_input_graph"),
                            "ref_A_missing_from_input": gta.get("reference_A_missing_from_input"),
                            "ref_B_available": gta.get("reference_B", {}).get("available"),
                            "ref_B_addresses": gta.get("reference_B", {}).get("addresses"),
                            "overlap_A_B": gta.get("overlap_A_B")})
        g = run_root / "graph" / c
        um, gx = read_json(g / "umdg_stats.json") or {}, read_json(g / "graphx_stats.json") or {}
        crawl = read_json(project_root / "data" / "raw" / c / "crawl_report.json") or {}
        if um or gx:
            runtime_rows.append({"case": c, "crawl_status": crawl.get("final_status"),
                                 "data_acquisition_s": crawl.get("crawl_duration_seconds"),
                                 "umdg_s": um.get("runtime_seconds"), "umdg_nodes": um.get("nodes"), "umdg_edges": um.get("edges"),
                                 "graphx_s": gx.get("runtime_seconds"), "graphx_hash_grouping_s": gx.get("hash_grouping_seconds"),
                                 "graphx_nodes": gx.get("nodes"), "graphx_edges": gx.get("edges"),
                                 "graphx_max_expanded_hop": (gx.get("hops") or {}).get("max_expanded_hop"),
                                 "graphx_max_node_hop": (gx.get("hops") or {}).get("max_node_hop")})
            ff = gx.get("fanout_filter") or {}
            fan_rows.append({"case": c, "enabled": ff.get("enabled"), "recipients_marked": ff.get("recipients_marked"),
                             "transfers_to_marked": ff.get("transfers_to_marked"),
                             "token_transfers_to_marked": ff.get("token_transfers_to_marked"),
                             "eth_value_to_marked": ff.get("eth_value_to_marked")})
        spg = read_json(g / "sp_graph_stats.json") or {}
        if spg.get("candidate_funnel"):
            fu = spg["candidate_funnel"]
            funnel_rows.append({"case": c, "unknown_in_graphx": fu.get("unknown_addresses_in_graphx"),
                                "with_history": fu.get("with_valid_transaction_history"),
                                "in_range": fu.get("in_candidate_range"), "sp_graphs": fu.get("converted_to_sp_graphs"),
                                "pred_sp": fu.get("predicted_sp"), "pred_non_sp": fu.get("predicted_non_sp"),
                                "agree_ettracker_sp": fu.get("predicted_sp_agreeing_with_ettracker_sp_label"),
                                "independently_verified": fu.get("independently_verified")})
        for variant in ("graphx", "graphx_nospd"):
            dj = read_json(run_root / "detection" / variant / c / "dense_subgraph.json") or {}
            if dj:
                dg = dj.get("diagnostics") or {}
                dense_rows.append({"case": c, "variant": variant, "S_dense": dj.get("suspicious_nodes"),
                                   "edges": dj.get("suspicious_edges"), "density": dj.get("density"),
                                   "g_best": dj.get("g_best"), "initial_size": dj.get("initial_size"),
                                   "runtime_s": dj.get("runtime_seconds"),
                                   "fanout_edges_excluded": (dj.get("scoring_edges") or {}).get("edges_excluded_fanout")})
                diag_rows.append({"case": c, "variant": variant, "range_checks": dg.get("checks"),
                                  "violations": dg.get("range_violations"), "nonfinite": dg.get("nonfinite"),
                                  "clip_alpha": (dg.get("clip_events") or {}).get("alpha", 0),
                                  "clip_beta": (dg.get("clip_events") or {}).get("beta", 0),
                                  "clip_gamma": (dg.get("clip_events") or {}).get("gamma", 0),
                                  "max_alpha": (dg.get("max_raw") or {}).get("alpha"),
                                  "max_beta": (dg.get("max_raw") or {}).get("beta"),
                                  "max_gamma": (dg.get("max_raw") or {}).get("gamma")})
            fj = read_json(run_root / "detection" / variant / c / "laundernet_final.json") or {}
            if fj and variant == "graphx":
                dense_rows[-1].update({"max_flow_paths": fj.get("max_flow_paths"),
                                       "est_flow_eth": fj.get("estimated_illicit_fund_flow_eth"),
                                       "backward_added": fj.get("backward_added_addresses"),
                                       "backward_max_hop": fj.get("backward_search_max_hop_reached")}) if dense_rows else None
    ev = pd.concat(ev_frames, ignore_index=True) if ev_frames else pd.DataFrame()
    st = pd.concat(st_frames, ignore_index=True) if st_frames else pd.DataFrame()
    ab = pd.concat(ab_frames, ignore_index=True) if ab_frames else pd.DataFrame()
    sens = pd.concat(sens_frames, ignore_index=True) if sens_frames else pd.DataFrame()
    reports = run_root / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    if not ev.empty:
        ev["method"] = pd.Categorical(ev["method"], [m for m in METHOD_ORDER if m in set(ev["method"])], ordered=True)
        ev = ev.sort_values(["case", "method"])
        ev.to_csv(reports / "rq1_all_cases.csv", index=False)
        agg = macro_micro(ev.astype({"method": str}))
        agg.to_csv(reports / "rq1_macro_micro.csv", index=False)
    else:
        agg = pd.DataFrame()
    training = read_json(run_root / "training" / "spd_gnn_training.json") or {}
    spd_eval = read_json(run_root / "training" / "spd_gnn_evaluation.json") or {}
    leakage = read_json(run_root / "training" / "leakage_audit.json") or {}

    L: list[str] = []
    L.append("# RQ1 Experimental Evaluation — LaunderNet (corrected run)\n")
    L.append(f"_Generated from `{run_root.relative_to(project_root) if run_root.is_relative_to(project_root) else run_root}` by "
             "`python -m laundernet.cli report-rq1`. Every value comes from result files; N/A = not computable "
             "or not run._\n")
    L.append("## 1. Experimental setup\n")
    snap = run_root / "config_snapshot"
    L.append(f"* Cases: {', '.join(cases)}\n* Configuration snapshot: `{snap.name}/` in the run directory\n"
             "* GraphX depth: see the `graphx_max_expanded_hop` / `graphx_max_node_hop` columns in Section 11 "
             "(seed = hop 0).\n* Environment: see `training/spd_gnn_training.json → environment`.\n")
    L.append("## 2. Dataset and ground truth\n")
    L.append("Reference A (ETTracker published) and Reference B (independently verified) are kept separate. "
             "Reference A favours the ETTracker baseline.\n\n" + md_table(pd.DataFrame(gt_rows)))
    L.append("\n### Evaluation-universe bookkeeping (Bug 4)\n")
    L.append("Universe = every address of the case's normalized transfers (EOA + internal + token) plus the seeds. "
             "FN are split into missing input data vs. detection.\n\n" + md_table(pd.DataFrame(book_rows)))
    L.append("\n## 3. GraphX / UMDG comparison\n")
    a = ev[ev["method"].astype(str).isin(["ETTracker", "UMDG", "GraphX"])] if not ev.empty else ev
    L.append(md_table(a[["case", "method", "ml_addresses", "ml_transactions", "sp_addresses", "labeled_sp", "precision",
                         "recall_end_to_end", "f1"]] if not a.empty else a))
    L.append("\n### Fan-out / dust filter (Bug 2)\n" + md_table(pd.DataFrame(fan_rows)))
    if not sens.empty:
        best = sens.sort_values(["case", "f1"], ascending=[True, False]).groupby("case").head(1)
        off = sens[sens["enabled"] == False]  # noqa: E712
        L.append("\nSensitivity (`fanout_sensitivity.csv`): filter disabled vs. best-F1 setting per case "
                 "(best-F1 is shown for analysis only; the reported run uses the configured setting).\n\n"
                 + md_table(pd.concat([off, best])[["case", "enabled", "max_recipients_per_hash", "max_recipients_per_source",
                                                     "min_leaf_eth", "min_leaf_token_share", "marked_recipients",
                                                     "graphx_ml_addresses", "precision", "recall", "f1"]]))
    L.append("\n## 4. SPD-GNN evaluation (leave-one-case-out)\n")
    if training:
        fold_rows = []
        for f in training.get("folds", []):
            t = f.get("test", {}) or {}
            fold_rows.append({"held_out": f.get("held_out_case"), "status": f.get("status"),
                              "test_roots": f.get("test_roots"), "pos": t.get("positives"), "neg": t.get("negatives"),
                              "precision": t.get("precision"), "recall": t.get("recall"), "f1": t.get("f1"),
                              "threshold": f.get("threshold"), "pos_weight_raw": f.get("pos_weight_raw"),
                              "pos_weight_used": f.get("pos_weight_used"),
                              "addr_disjoint_recall": (f.get("test_address_disjoint") or {}).get("recall"),
                              "train_s": f.get("training_seconds"), "infer_s": f.get("inference_seconds")})
        L.append(md_table(pd.DataFrame(fold_rows)))
        pooled = training.get("pooled_test") or {}
        L.append(f"\nPooled held-out confusion matrix [[TN, FP], [FN, TP]]: `{pooled.get('confusion_matrix')}` "
                 f"(support {pooled.get('support')}); macro over folds: "
                 f"{ {k: _fmt((v or {}).get('mean')) for k, v in (training.get('macro_test') or {}).items()} }.\n")
        L.append(f"Evaluation reproduced from checkpoints + manifest: **{_fmt(spd_eval.get('all_reproduced'))}**.\n")
        shared = (leakage.get("sp_roots_shared_with_other_cases") or {})
        if shared:
            L.append("\nLeakage audit — SP roots that are also roots in other cases:\n\n"
                     + md_table(pd.DataFrame([{"case": k, **v} for k, v in shared.items()])))
    else:
        L.append("_SPD-GNN not trained in this run._\n")
    L.append("\n### Candidate coverage\n" + md_table(pd.DataFrame(funnel_rows)))
    L.append("\n## 5. Suspicion scoring (Bug 1 checks)\n")
    L.append("All normalised terms must lie in [0,1]; `violations` counts values outside the range before the "
             "safeguard clip.\n\n" + md_table(pd.DataFrame(diag_rows), 4))
    L.append("\n## 6. Dense subgraph and maximum flow\n" + md_table(pd.DataFrame(dense_rows)))
    L.append("\n### Stage-wise evaluation of the LaunderNet output (GraphX → dense → max-flow/backward → final)\n")
    L.append(md_table(st[["case", "method", "stage", "addresses", "precision", "recall_end_to_end", "f1",
                          "fn_missing_data", "fn_algorithm"]] if not st.empty else st))
    L.append("\n## 7–9. Method comparison (precision, recall, F1, MCR)\n")
    if not ev.empty:
        L.append(md_table(ev[["case", "method", "ml_addresses", "ml_transactions", "sp_addresses", "labeled_sp",
                              "precision", "recall_end_to_end", "recall_available", "f1", "mcr", "mcr_seed_scope",
                              "expansion_rate_verified", "runtime_seconds"]].astype({"method": str})))
        L.append("\n**Averages.** Macro = mean of per-case values over the cases where the metric is defined "
                 "(`n_*` columns); micro = recomputed from pooled TP/FP/FN, and pooled ETH amounts for MCR.\n\n"
                 + md_table(agg))
        L.append("\n**MCR accounting (Bug 3).** A_raw is the old numerator (ETH sent by the detected set, repeated "
                 "flows included); A_unique is the seed-originated max flow into the set.\n\n"
                 + md_table(ev[["case", "method", "A_raw_eth", "A_unique_eth", "A_seed_eth", "A_stolen_eth", "mcr",
                                "mcr_seed_scope"]].astype({"method": str})))
    L.append("\n## 8. Ablation: LaunderNet without SPD-GNN\n")
    if not ev.empty:
        ab2 = ev[ev["method"].astype(str).isin(["LaunderNet - SPD-GNN", "LaunderNet"])]
        L.append(md_table(ab2[["case", "method", "ml_addresses", "ml_transactions", "sp_addresses", "labeled_sp",
                               "precision", "recall_end_to_end", "f1", "mcr_seed_scope", "runtime_seconds"]].astype({"method": str})))
    L.append("\n### Suspicion-dimension ablation (Experiment C)\n" + md_table(ab))
    L.append("\n## 10. Independently verified expansion rate\n")
    if not ev.empty:
        L.append("Expansion is counted only against Reference B (independently verified, with provenance). "
                 "Unverified differences from ETTracker are shown for context and are not discoveries.\n\n"
                 + md_table(ev[["case", "method", "expansion_baseline", "additional_vs_baseline",
                                "additional_in_reference_A", "additional_verified", "expansion_rate_verified",
                                "expansion_rate_unverified"]].astype({"method": str})))
    L.append("\n## 11. Runtime: UMDG vs GraphX (data acquisition separated)\n" + md_table(pd.DataFrame(runtime_rows), 4))
    if runtime_rows:
        rt = pd.DataFrame(runtime_rows)
        L.append(f"\nAggregate tracking time: UMDG {_fmt(_num(rt['umdg_s']).sum(), 4)} s, "
                 f"GraphX {_fmt(_num(rt['graphx_s']).sum(), 4)} s (same input data and machine).\n")
    L.append("\n## Before vs after\n")
    if baseline_summary and baseline_summary.exists():
        bs = read_json(baseline_summary) or {}
        bev = pd.DataFrame(bs.get("evaluation") or [])
        if not bev.empty and not ev.empty:
            cols = [c for c in ("case", "method", "precision", "recall_end_to_end", "f1", "mcr", "mcr_seed_scope",
                                "ml_addresses") if c in ev.columns]
            cur = ev.astype({"method": str})[cols].rename(columns={"recall_end_to_end": "recall"})
            old_cols = [c for c in ("case", "method", "precision", "recall", "f1", "mcr", "mcr_uncapped", "ml_addresses")
                        if c in bev.columns]
            old = bev[old_cols].copy()
            old["baseline_label"] = old["method"]
            old["method"] = old["method"].map(lambda m: BASELINE_METHOD_MAP.get(m, m))
            j = old.merge(cur, on=["case", "method"], how="outer", suffixes=("_before", "_after"))
            j = j[["case", "baseline_label", "method"] + [c for c in j.columns if c not in ("case", "baseline_label", "method")]]
            L.append("Method names of the earlier archive are mapped to the corrected names below. "
                     "Where the **output definition changed**, before/after values measure different sets and are "
                     "not a like-for-like improvement:\n\n" + md_table(pd.DataFrame(
                         [{"earlier label": k, "corrected method": v, "definition change": BASELINE_METHOD_NOTE[k]}
                          for k, v in BASELINE_METHOD_MAP.items()])) + "\n")
            L.append("`mcr_before` is the earlier capped ETH-sent ratio (`mcr_uncapped` shows the uncapped value); "
                     "`mcr_after` is the corrected unique-flow MCR (N/A without `stolen_amount_eth`). "
                     "They are different quantities.\n\n")
            L.append(md_table(j.sort_values(["case", "method"])))
        dense_b = bs.get("dense") or {}
        if dense_b:
            L.append("\nBaseline dense-subgraph g_best: " + ", ".join(f"{k}: {_fmt(v.get('g_best'))}" for k, v in dense_b.items()) + "\n")
        if bs.get("training"):
            L.append(f"\nBaseline SPD-GNN: {bs['training']}\n")
    else:
        L.append("_No imported baseline. Run `python -m laundernet.cli import-baseline --source <zip or dir>`._\n")
    L.append("\n## 12. Case-by-case discussion\n")
    if not ev.empty:
        for c in cases:
            d = ev[ev["case"] == c].astype({"method": str}).set_index("method")
            if d.empty:
                continue
            parts = []
            for m in ("ETTracker", "GraphX", "LaunderNet", "DenseFlow+"):
                if m in d.index:
                    parts.append(f"{m} F1 {_fmt(d.loc[m, 'f1'])} (P {_fmt(d.loc[m, 'precision'])}, "
                                 f"R {_fmt(d.loc[m, 'recall_end_to_end'])})")
            L.append(f"* **{c}** — " + "; ".join(parts) + f". Crawl status: {d['crawl_status'].iloc[0]}.\n")
    L.append("\n## 13. Limitations and threats to validity\n")
    L.append("* Reference A is ETTracker's own published output; it is pseudo-ground truth and biased towards ETTracker.\n"
             "* Without Reference B files, no independently verified expansion can be claimed.\n"
             "* MCR requires a documented stolen ETH amount per case; token heists are outside the ETH flow scope.\n"
             "* The experiment deliberately uses GraphX max_depth = 1; conclusions do not transfer to deeper tracking.\n"
             "* DenseFlow/DenseFlow+ are re-implementations from the published equations on the shared dataset.\n"
             "* Hypotheses are supported only where the tables above show it; this report makes no other claims.\n")
    path = reports / "rq1_experimental_evaluation.md"
    path.write_text("".join(x if x.endswith("\n") else x + "\n" for x in L), encoding="utf-8")
    return path
