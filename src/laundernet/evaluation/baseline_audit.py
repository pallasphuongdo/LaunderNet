"""Audit of an earlier (pre-correction) experiment archive.

Reads only the files of the imported archive (results/baseline/<name>/...) and writes
reports/baseline_audit.md plus baseline_audit.json.  Every number comes from those files;
nothing is recomputed from transactions (the archive holds none).  Missing files -> N/A.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from .rq1_report import md_table


def _find(root: Path, rel: str) -> Path | None:
    hits = sorted(root.rglob(rel))
    return hits[0] if hits else None


def _json(p: Path | None) -> dict[str, Any]:
    if p is None or not p.exists():
        return {}
    try:
        return json.loads(p.read_text())
    except Exception:
        return {}


def _case_dir(root: Path, kind: str, case: str) -> Path | None:
    hits = [p for p in root.rglob(case) if p.is_dir() and p.parent.name == kind]
    return hits[0] if hits else None


def audit(root: Path, cases: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {"archive": str(root), "cases": {}}
    ev_p = _find(root, "all_cases_evaluation.csv")
    ev = pd.read_csv(ev_p) if ev_p else pd.DataFrame()
    out["evaluation"] = ev
    for case in cases:
        det, gr, evd = (_case_dir(root, k, case) for k in ("detection", "graph", "evaluation"))
        c: dict[str, Any] = {}
        # ---------------------------------------------------------------- Bug 1
        dense = _json(det / "dense_subgraph.json" if det else None)
        c["g_best"] = dense.get("g_best")
        c["dense_nodes"] = dense.get("suspicious_nodes")
        c["initial_size"] = dense.get("initial_size")
        if det and (det / "suspicion_scores.csv").exists():
            s = pd.read_csv(det / "suspicion_scores.csv")
            for col in ("phi_S", "phi_V"):
                if col in s:
                    c[f"{col}_min"] = float(s[col].min())
                    c[f"{col}_negative_nodes"] = int((s[col] < 0).sum())
            for col in ("gamma_raw", "kl", "bal"):
                if col in s:
                    c[f"{col}_max"] = float(s[col].max())
            if "gamma_norm_divisor" in s:
                c["gamma_divisor"] = float(s["gamma_norm_divisor"].iloc[0])
                if "bal" in s and "kl" in s:
                    # γ reachable once the complement fills up: bal·KL / frozen divisor (upper estimate)
                    c["gamma_reachable_estimate"] = float((s["bal"].max() * s["kl"].max()) / c["gamma_divisor"]) \
                        if c["gamma_divisor"] > 0 else None
            if "f" in s:
                c["f_max_initial"] = float(s["f"].max())
        if det and (det / "dense_trajectory.csv").exists():
            t = pd.read_csv(det / "dense_trajectory.csv")
            if len(t):
                c["g_initial"] = float(t["g"].iloc[0])
                c["g_trajectory_max"] = float(t["g"].max())
                c["g_max_step"] = int(t.loc[t["g"].idxmax(), "step"])
                c["trajectory_steps"] = int(len(t))
        # ---------------------------------------------------------------- depth / Bug 2
        gx = _json(gr / "graphx_stats.json" if gr else None)
        st = gx.get("stats", {})
        c["graphx_config_max_depth"] = gx.get("max_depth")
        c["graphx_processed_addresses"] = st.get("processed_addresses")
        c["graphx_dequeued_without_history"] = st.get("dequeued_without_history")
        c["graphx_skipped_depth"] = st.get("skipped_depth", 0)
        c["graphx_beyond_depth"] = st.get("beyond_depth", 0)
        roles = gx.get("summary", {}).get("roles", {})
        c["graphx_leaf_ml"] = roles.get("leaf_ml")
        c["graphx_nodes"], c["graphx_edges"] = gx.get("nodes"), gx.get("edges")
        c["graphx_hash_groups"] = gx.get("hash_groups")
        c["graphx_edge_types"] = gx.get("summary", {}).get("edge_types")
        um = _json(gr / "umdg_stats.json" if gr else None)
        c["umdg_nodes"], c["umdg_edges"] = um.get("nodes"), um.get("edges")
        crawl = _json(_find(root, f"{case}_crawl_report.json"))
        c["crawl_max_depth"] = crawl.get("max_depth")
        c["crawl_status"] = crawl.get("final_status")
        c["crawl_addresses"] = crawl.get("addresses_crawled")
        c["crawl_seconds"] = crawl.get("crawl_duration_seconds")
        # ---------------------------------------------------------------- Bug 5
        a = _json(det / "denseflow_result.json" if det else None)
        b = _json(det / "denseflowplus_result.json" if det else None)
        if a and b:
            c["denseflow_S_equal"] = set(a.get("S_star", [])) == set(b.get("S_star", []))
            c["denseflow_M_equal"] = set(a.get("M", [])) == set(b.get("M", []))
            c["denseflow_g_best"], c["denseflowplus_g_best"] = a.get("g_best"), b.get("g_best")
        # ---------------------------------------------------------------- runtime
        tm = _json(evd / "timings.json" if evd else None)
        c["timings"] = {k: (v.get("seconds") if isinstance(v, dict) else None) for k, v in tm.items()
                        if isinstance(v, dict)}
        out["cases"][case] = c
    # -------------------------------------------------------------------- Bug 6
    tr = _json(_find(root, "spd_gnn_training.json"))
    evs = _json(_find(root, "spd_gnn_evaluation.json"))
    sp: dict[str, Any] = {k: tr.get(k) for k in ("pos_weight", "train_nodes_pos", "train_nodes_neg", "train_graphs",
                                                 "val_graphs", "test_graphs", "best_epoch", "epochs_run")}
    sp["training_test_roots"] = (tr.get("test") or {}).get("root", {}).get("support")
    sp["training_test_root_positives"] = (tr.get("test") or {}).get("root", {}).get("positives")
    sp["evaluation_roots"] = (evs.get("root") or {}).get("support")
    sp["evaluation_root_positives"] = (evs.get("root") or {}).get("positives")
    split = tr.get("split_roots") or {}
    if split:
        tr_s, va_s, te_s = (set(split.get(k, [])) for k in ("train", "val", "test"))
        sp["test_roots_also_in_train_list"] = len(te_s & tr_s)
        sp["test_roots_also_in_val_list"] = len(te_s & va_s)
        sp["unique_test_root_addresses"] = len(te_s)
    sp["root_level_pos_weight_test_estimate"] = (
        (sp["training_test_roots"] - sp["training_test_root_positives"]) / sp["training_test_root_positives"]
        if sp.get("training_test_roots") and sp.get("training_test_root_positives") else None)
    sp["config"] = tr.get("config")
    out["spd_gnn"] = sp
    return out


def _fmt(x: Any) -> str:
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return "N/A"
    if isinstance(x, float):
        return f"{x:.3e}" if (abs(x) >= 1e5 or (0 < abs(x) < 1e-3)) else f"{x:.4g}"
    return str(x)


def write_report(a: dict[str, Any], project_root: Path, name: str) -> Path:
    cases = list(a["cases"])
    C = a["cases"]
    try:
        a = {**a, "archive": str(Path(a["archive"]).relative_to(project_root))}
    except ValueError:
        pass
    L = [f"# Baseline audit — `{name}` (pre-correction experiment)\n",
         f"_Generated by `python -m laundernet.cli audit-baseline --baseline {name}` from `{a['archive']}`. "
         "Every value is read from the archive's own files; N/A = not present in the archive._\n",
         "The archive contains result files only (no raw or normalised transactions, no graphs, no labels). "
         "Diagnostics that need transactions are therefore not possible from it.\n"]
    ev: pd.DataFrame = a["evaluation"]
    if len(ev):
        L.append("## 1. Reported metrics (as produced by the earlier code)\n")
        cols = [c for c in ("case", "method", "precision", "recall", "f1", "mcr", "mcr_uncapped", "ml_addresses",
                            "ml_transactions", "sp_addresses", "labeled_sp", "tp", "fp", "fn", "ground_truth_size",
                            "truth_in_dataset") if c in ev]
        L.append(md_table(ev[cols]))
    L.append("\n## 2. GraphX depth actually expanded\n"
             "Config depth vs. what the counters show. An address can only be expanded if its history was "
             "crawled; `dequeued_without_history` addresses were reached but not expanded.\n")
    L.append(md_table(pd.DataFrame([{"case": k, "crawl.max_depth": _fmt(v.get("crawl_max_depth")),
                                     "graphx.max_depth (config)": _fmt(v.get("graphx_config_max_depth")),
                                     "processed (expanded)": _fmt(v.get("graphx_processed_addresses")),
                                     "dequeued_without_history": _fmt(v.get("graphx_dequeued_without_history")),
                                     "skipped_depth": _fmt(v.get("graphx_skipped_depth")),
                                     "beyond_depth": _fmt(v.get("graphx_beyond_depth")),
                                     "crawled addresses": _fmt(v.get("crawl_addresses")),
                                     "crawl status": _fmt(v.get("crawl_status"))} for k, v in C.items()])))
    L.append("\n## 3. Bug 1 — suspicion peeling\n")
    L.append(md_table(pd.DataFrame([{"case": k, "g_best": _fmt(v.get("g_best")), "g_initial": _fmt(v.get("g_initial")),
                                     "g_max (trajectory)": _fmt(v.get("g_trajectory_max")),
                                     "step of g_max / steps": f"{_fmt(v.get('g_max_step'))} / {_fmt(v.get('trajectory_steps'))}",
                                     "γ divisor (frozen)": _fmt(v.get("gamma_divisor")),
                                     "max bal·KL / divisor": _fmt(v.get("gamma_reachable_estimate")),
                                     "Φ_V min": _fmt(v.get("phi_V_min")),
                                     "nodes Φ_V<0": _fmt(v.get("phi_V_negative_nodes"))} for k, v in C.items()])))
    L.append("\n## 4. Bug 2 — fan-out (GraphX)\n")
    L.append(md_table(pd.DataFrame([{"case": k, "graphx nodes": _fmt(v.get("graphx_nodes")),
                                     "edges": _fmt(v.get("graphx_edges")), "hash groups": _fmt(v.get("graphx_hash_groups")),
                                     "leaf_ml": _fmt(v.get("graphx_leaf_ml")), "edge types": _fmt(v.get("graphx_edge_types")),
                                     "dense nodes": _fmt(v.get("dense_nodes"))} for k, v in C.items()])))
    L.append("\n## 5. Bug 5 — DenseFlow vs DenseFlow+\n")
    L.append(md_table(pd.DataFrame([{"case": k, "S* identical": _fmt(v.get("denseflow_S_equal")),
                                     "M identical": _fmt(v.get("denseflow_M_equal")),
                                     "g_best DenseFlow": _fmt(v.get("denseflow_g_best")),
                                     "g_best DenseFlow+": _fmt(v.get("denseflowplus_g_best"))} for k, v in C.items()])))
    sp = a["spd_gnn"]
    L.append("\n## 6. Bug 6 — SPD-GNN\n")
    L.append(md_table(pd.DataFrame([{"quantity": k, "value": _fmt(v)} for k, v in sp.items() if k != "config"])))
    L.append("\n## 7. Runtime (seconds, from timings.json)\n")
    keys = ["crawl", "normalize", "umdg_tracking", "graphx_initial_tracking", "graphx_tracking", "dense_subgraph",
            "max_flow", "baseline_DenseFlow", "baseline_DenseFlowPlus"]
    L.append(md_table(pd.DataFrame([{"case": k, **{kk: _fmt(v.get("timings", {}).get(kk)) for kk in keys}}
                                    for k, v in C.items()])))
    p = project_root / "reports" / "baseline_audit.md"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(L) + "\n")
    jj = {k: v for k, v in a.items() if k != "evaluation"}
    (project_root / "reports" / "baseline_audit.json").write_text(json.dumps(jj, indent=2, default=str))
    return p
