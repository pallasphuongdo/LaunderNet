"""Stage functions behind every CLI command (one place, one data flow).

Corrected pipeline (see reports/implementation_audit.md)

    fetch → validate-data → normalize
      → build-graphx --mode initial            (heuristic isTrackable; for SP-Graphs)
      → build-sp-graphs → train-spd-gnn (leave-one-case-out) → evaluate-spd-gnn → predict-sp
      → build-graphx --mode updated / nospd    (LaunderNet / ablation "LaunderNet − SPD-GNN")
      → build-umdg (UMDG w/o SPD-GNN, ETTracker with SPD-GNN)
      → score-* → detect-dense-subgraph (ranking) → trace-max-flow (max flow + Algorithm 5)
      → run-baselines (DenseFlow, DenseFlow+) → compare → report-rq1

LaunderNet output stages (Phase 2), each evaluated separately:
  Stage 1  A_GraphX           ML addresses of the GraphX/EMDG reconstruction (primary output)
  Stage 2  S_dense            dense-subgraph ranking (analysis layer; never replaces A_GraphX)
  Stage 3  A_path_added       max-flow-connected + backward-search sources (non-SP)
  Final    A_final = A_GraphX ∪ A_path_added, every address with its provenance

All derived outputs go to results/<run>/ (default run from configs/experiment.yaml),
so earlier experiments are never overwritten.
"""
from __future__ import annotations

import asyncio
import json
import shutil
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd

from .data.normalizer import normalize_case
from .data.reference import ground_truth_audit, load_ground_truth, load_reference_b
from .graph.emdg import ML_ROLES, SP_ROLES, annotate_emdg, emdg_summary, ml_addresses, sp_addresses, truthy
from .graph.graph_builder import (CaseData, Trackability, load_case_data, load_flow_graph, save_flow_graph)
from .graph.graph_utils import FanoutFilter, SPLabels, TransferPolicy
from .graph.graphx import GraphXTracker
from .sp.sp_dataset import load_sp_labels
from .utils.config import Paths, load_cases, load_dotenv, load_yaml
from .utils.logging import get_logger
from .utils.timing import StageTimer, environment_info, process_peak_rss_mb, read_json, write_json

log = get_logger("pipeline")

# graph kind -> display name
VARIANTS = {"graphx": "LaunderNet", "graphx_nospd": "LaunderNet - SPD-GNN"}
NON_ML_ROLES = set(SP_ROLES) | {"high_activity", "fanout_dust"}


# ============================================================================ context
@dataclass
class Context:
    paths: Paths
    cases: dict[str, dict[str, Any]]
    crawler: dict[str, Any]
    graphx: dict[str, Any]
    umdg: dict[str, Any]
    spd: dict[str, Any]
    susp: dict[str, Any]
    dense: dict[str, Any]
    exp: dict[str, Any]
    policy: TransferPolicy
    _sp: SPLabels | None = None
    timers: dict[str, StageTimer] = field(default_factory=dict)

    @classmethod
    def create(cls, root: Path | None = None, run: str | None = "default") -> "Context":
        """run="default" → configs/experiment.yaml `default_run`; run=None or "legacy" → old layout."""
        base = Paths(root)
        load_dotenv(base.root)
        exp = load_yaml("experiment.yaml", base.root)
        if run == "default":
            run = exp.get("default_run")
        if run in ("legacy", ""):
            run = None
        paths = Paths(base.root, run)
        gx = load_yaml("graphx.yaml", paths.root)
        ctx = cls(paths, load_cases(paths.root), load_yaml("crawler.yaml", paths.root), gx,
                  load_yaml("umdg.yaml", paths.root), load_yaml("spd_gnn.yaml", paths.root),
                  load_yaml("suspicion.yaml", paths.root), load_yaml("dense_subgraph.yaml", paths.root),
                  exp, TransferPolicy.from_config(gx))
        if run:
            Paths.ensure(paths.results)
            snap = paths.results / "config_snapshot"
            Paths.ensure(snap)
            for f in (paths.root / "configs").glob("*.yaml"):
                shutil.copyfile(f, snap / f.name)
        return ctx

    @property
    def sp(self) -> SPLabels:
        if self._sp is None:
            terminal = self.graphx.get("terminal_sp_categories", ["Mixer", "CrossChain", "CEX"])
            self._sp = load_sp_labels(self.paths.labels, terminal)
            if self._sp is None:
                log.warning("data/labels/sp_dataset.csv.gz not found — no SP labels (run build-sp-dataset)")
                self._sp = SPLabels(terminal_categories=terminal)
        return self._sp

    def timer(self, case: str) -> StageTimer:
        return self.timers.setdefault(case, StageTimer())

    def save_timings(self, case: str) -> None:
        path = self.paths.result_dir("evaluation", case) / "timings.json"
        old = read_json(path, {}) or {}
        old.update(self.timer(case).to_dict())
        old["peak_rss_mb"] = process_peak_rss_mb()
        write_json(path, old)


def result_path(ctx: Context, kind: str, case: str, name: str) -> Path:
    return Paths.ensure(ctx.paths.result_dir(kind, case)) / name


def det_dir(ctx: Context, variant: str, case: str) -> Path:
    return Paths.ensure(ctx.paths.results / "detection" / variant / case)


# ============================================================================ data
def fetch(ctx: Context, case: str, resume: bool = True, transport=None) -> dict[str, Any]:
    import os

    from .data.crawler import crawl_case

    key = os.environ.get(ctx.crawler.get("etherscan", {}).get("api_key_env", "ETHERSCAN_API_KEY"))
    sp = load_sp_labels(ctx.paths.labels, ctx.graphx.get("terminal_sp_categories", []))
    if sp is None:
        log.warning("SP-Dataset not built yet: labeled SP recipients cannot be skipped (more requests). "
                    "Run `build-sp-dataset` first for an efficient crawl.")
    if not resume:
        raw = ctx.paths.raw_case(case)
        if (raw / "checkpoint.json").exists():
            (raw / "checkpoint.json").unlink()
    with ctx.timer(case).stage("crawl", track_memory=False):
        report = asyncio.run(crawl_case(ctx.cases[case], ctx.crawler, ctx.paths, ctx.policy, sp, key, resume, transport))
    ctx.save_timings(case)
    return report


def validate(ctx: Context, case: str) -> dict[str, Any]:
    from .data.validator import build_crawl_report

    return build_crawl_report(case, ctx.paths)


class InputDataError(RuntimeError):
    """The raw or processed input of a case is missing, incomplete or corrupt."""


def raw_input_check(ctx: Context, case: str) -> dict[str, Any]:
    """Re-verify the raw crawl of a case from disk (rewrites crawl_report.json)."""
    from .data.validator import build_crawl_report

    rep = build_crawl_report(case, ctx.paths)
    raw = ctx.paths.raw_case(case)
    write_json(raw / "crawl_report.json", rep)
    return rep


def normalize(ctx: Context, case: str) -> dict[str, Any]:
    """Rebuild data/processed/<case>/ from the raw crawl.  Refuses (and leaves the existing
    processed files untouched) unless the raw crawl re-verifies as COMPLETE: an incomplete
    raw folder would otherwise silently produce a partial or empty transfer table."""
    raw = ctx.paths.raw_case(case)
    n_raw = len(list((raw / "address").glob("*.json.gz"))) if (raw / "address").exists() else 0
    rep0 = raw_input_check(ctx, case)
    if n_raw == 0 or rep0.get("final_status") != "COMPLETE":
        probs = rep0.get("problems", [])
        raise InputDataError(
            f"[{case}] raw crawl is {rep0.get('final_status')} ({n_raw} raw address files; "
            f"{len(probs)} problems, e.g. {probs[:2]}). Refusing to normalize: the existing "
            f"data/processed/{case}/ was NOT modified. Restore the raw data, or run with "
            f"--skip-normalize to use verified existing processed tables.")
    with ctx.timer(case).stage("normalize"):
        df, meta, rep = normalize_case(raw)
    out = Paths.ensure(ctx.paths.processed_case(case))
    df.to_csv(out / "transfers.csv.gz", index=False, compression="gzip")
    meta.to_csv(out / "address_meta.csv", index=False)
    crawl = read_json(ctx.paths.raw_case(case) / "crawl_report.json", {}) or {}
    rep["crawl_status"] = crawl.get("final_status", "UNKNOWN")
    write_json(out / "normalize_report.json", rep)
    ctx.save_timings(case)
    return rep


def verify_processed(ctx: Context, case: str) -> dict[str, Any]:
    """Check that the existing processed tables of a case are complete files and readable;
    returns their checksums for the run's input provenance.  Raises InputDataError otherwise."""
    import gzip
    import hashlib

    d = ctx.paths.processed_case(case)
    info: dict[str, Any] = {"case": case, "source": "existing processed tables (not re-normalized)",
                            "raw_crawl_status": crawl_status(ctx, case), "files": {}}
    for name in ("transfers.csv.gz", "address_meta.csv"):
        f = d / name
        if not f.exists():
            raise InputDataError(f"[{case}] {f} missing")
        if name.endswith(".gz"):
            try:
                with gzip.open(f, "rb") as fh:
                    while fh.read(1 << 20):
                        pass
            except (OSError, EOFError) as e:
                raise InputDataError(f"[{case}] {f} is truncated or corrupt ({e}); restore it or recrawl")
        info["files"][name] = {"bytes": f.stat().st_size,
                               "sha256": hashlib.sha256(f.read_bytes()).hexdigest()}
    t = pd.read_csv(d / "transfers.csv.gz", usecols=["from"])
    if len(t) == 0:
        raise InputDataError(f"[{case}] {d / 'transfers.csv.gz'} has no rows")
    info["transfers"] = int(len(t))
    return info


def case_data(ctx: Context, case: str) -> CaseData:
    return load_case_data(ctx.paths, ctx.cases[case])


def input_universe(data: CaseData) -> set[str]:
    t = data.transfers
    u = (set(t["from"]) | set(t["to"])) if len(t) else set()
    u |= set(data.seeds)
    u.discard("")
    return u


def crawl_status(ctx: Context, case: str) -> str:
    rep = read_json(ctx.paths.raw_case(case) / "crawl_report.json", {}) or {}
    return rep.get("final_status", "UNKNOWN")


# ============================================================================ graphs
def load_predictions(ctx: Context, case: str) -> dict[str, float] | None:
    p = ctx.paths.result_dir("training") / "predictions" / f"{case}.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p)
    return dict(zip(df["address"], df["p_sp"].astype(float)))


def prediction_threshold(ctx: Context, case: str) -> float:
    p = ctx.paths.result_dir("training") / "predictions" / f"{case}.csv"
    if p.exists():
        df = pd.read_csv(p)
        if len(df) and "threshold" in df.columns:
            return float(df["threshold"].iloc[0])
    return float(ctx.spd["inference"]["threshold"])


def build_umdg(ctx: Context, case: str, with_spd: bool = False) -> dict[str, Any]:
    """kind 'umdg' = UMDG w/o SPD-GNN (ETTracker paper RQ1 setting);
    kind 'ettracker' = UMDG + the same SPD-GNN predictions (full ETTracker)."""
    from .baselines.ettracker import run_ettracker

    data = case_data(ctx, case)
    preds = load_predictions(ctx, case) if with_spd else None
    if with_spd and preds is None:
        raise FileNotFoundError("SPD-GNN predictions missing: run train-spd-gnn and predict-sp first")
    kind = "ettracker" if with_spd else "umdg"
    cfg = {**ctx.umdg, "use_spd_gnn": with_spd}
    with ctx.timer(case).stage(f"{kind}_tracking"):
        res = run_ettracker(data, ctx.sp, ctx.policy, ctx.graphx, cfg, preds, prediction_threshold(ctx, case))
    meta = {**res["meta"], "summary": res["summary"]}
    save_flow_graph(res["graph"], ctx.paths.graph_dir(kind, case), meta)
    write_json(result_path(ctx, "graph", case, f"{kind}_stats.json"), meta)
    ctx.save_timings(case)
    return meta


GRAPHX_MODES = {"initial": ("graphx_initial", "heuristic"), "updated": ("graphx", "spd"),
                "nospd": ("graphx_nospd", "none")}


def build_graphx(ctx: Context, case: str, mode: str = "auto") -> dict[str, Any]:
    """mode: initial | updated | nospd | auto (initial + nospd, + updated when predictions exist)."""
    data = case_data(ctx, case)
    preds = load_predictions(ctx, case)
    thr = prediction_threshold(ctx, case)
    if mode == "auto":
        modes = ["initial", "nospd"] + (["updated"] if preds is not None else [])
    else:
        modes = [mode]
    if "updated" in modes and preds is None:
        raise FileNotFoundError("No SPD-GNN predictions: run train-spd-gnn and predict-sp first")
    depth = int(ctx.graphx.get("max_depth", 1))
    crawl_depth = int(ctx.crawler.get("crawl", {}).get("max_depth", depth))
    if crawl_depth < depth:
        log.warning("crawler max_depth %d < graphx max_depth %d: GraphX will find no history beyond hop %d",
                    crawl_depth, depth, crawl_depth)
    fan = FanoutFilter.from_config(ctx.graphx)
    out: dict[str, Any] = {}
    for m in modes:
        kind, tmode = GRAPHX_MODES[m]
        track = Trackability(ctx.sp, data.activity, ctx.graphx, mode=tmode, predictions=preds if tmode == "spd" else None,
                             threshold=thr)
        tracker = GraphXTracker(data, ctx.policy, track, depth, int(ctx.graphx.get("max_queue_addresses", 100000)), fan)
        with ctx.timer(case).stage(f"{kind}_tracking"):
            g, meta = tracker.run()
            annotate_emdg(g, ctx.sp)
        meta.update({"summary": emdg_summary(g), "spd_gnn_feedback": tmode == "spd", "crawl_max_depth": crawl_depth,
                     "original_methodology_max_depth": ctx.graphx.get("original_max_depth", 15),
                     "crawl_status": crawl_status(ctx, case)})
        save_flow_graph(g, ctx.paths.graph_dir(kind, case), meta)
        write_json(result_path(ctx, "graph", case, f"{kind}_stats.json"), meta)
        pd.DataFrame(tracker.fanout_log).to_csv(result_path(ctx, "graph", case, f"{kind}_fanout_filtered.csv"), index=False)
        if kind == "graphx":
            write_json(result_path(ctx, "graph", case, "emdg_stats.json"), meta["summary"])
        out[kind] = meta
    ctx.save_timings(case)
    return out


def load_graph(ctx: Context, kind: str, case: str) -> tuple[nx.MultiDiGraph, dict[str, Any]]:
    d = ctx.paths.graph_dir(kind, case)
    if not (d / "nodes.csv").exists():
        raise FileNotFoundError(f"{d} missing — build it first")
    return load_flow_graph(d)


def roles(g: nx.MultiDiGraph) -> dict[str, str]:
    return {a: d.get("role", "other") for a, d in g.nodes(data=True)}


# ============================================================================ SPD-GNN
def build_sp_graphs(ctx: Context, case: str) -> dict[str, Any]:
    import torch

    from .sp.sp_graph import compute_node_features, make_sp_graph

    data = case_data(ctx, case)
    g, _ = load_graph(ctx, "graphx_initial", case)
    cfg = ctx.spd["sp_graph"]
    n = int(cfg.get("backward_depth", 2))
    cap = int(cfg.get("max_nodes", 5000))
    role = roles(g)

    def label_of(a: str) -> int:
        r = role.get(a)
        if r == "known_sp":
            return 1
        if r in ML_ROLES:
            return 0
        return -1

    track = Trackability(ctx.sp, data.activity, ctx.graphx)
    sp_roots = sorted(a for a, r in role.items() if r == "known_sp" and g.in_degree(a) > 0)
    ml_roots = sorted(a for a, r in role.items() if r in ML_ROLES) if cfg.get("ml_root_graphs", True) else []
    unknown = [a for a in g.nodes() if not ctx.sp.is_sp(a) and a not in set(data.seeds)]
    with_hist = [a for a in unknown if data.activity.count(a)[0] is not None]
    cand_roots = sorted(a for a in g.nodes() if track.is_spd_candidate(a))
    is_contract = dict(zip(data.meta["address"], data.meta["is_contract"])) if "is_contract" in data.meta.columns else {}
    stable = ctx.graphx.get("token_policy", {}).get("stablecoins", {})
    feats = compute_node_features(data.transfers, g.nodes(), is_contract, {k.lower(): v for k, v in stable.items()})
    train, cands = [], []
    with ctx.timer(case).stage("sp_graph_construction"):
        for r in sp_roots + ml_roots:
            train.append(make_sp_graph(case, g, r, n, label_of, feats, cap).to_dict())
        for r in cand_roots:
            cands.append(make_sp_graph(case, g, r, n, label_of, feats, cap, root_label=-1).to_dict())
    out = Paths.ensure(ctx.paths.graphs / "sp_graphs")
    torch.save({"train": train, "candidates": cands}, out / f"{case}.pt")
    stats = {"case": case, "sp_root_graphs": len(sp_roots), "ml_root_graphs": len(ml_roots),
             "candidate_graphs": len(cands), "truncated": int(sum(x["truncated"] for x in train + cands)),
             "avg_nodes": float(np.mean([len(x["nodes"]) for x in train])) if train else 0.0, "backward_depth": n,
             "candidate_funnel": {
                 "unknown_addresses_in_graphx": len(unknown),
                 "with_valid_transaction_history": len(with_hist),
                 "in_candidate_range": len(cand_roots),
                 "range": [ctx.graphx["trackability"]["low_activity_max"], ctx.graphx["trackability"]["spd_candidate_max"]],
                 "converted_to_sp_graphs": len(cands),
                 "note": ("Candidates are unlabeled GraphX addresses whose crawled history has "
                          f"{ctx.graphx['trackability']['low_activity_max']}–{ctx.graphx['trackability']['spd_candidate_max']} "
                          "transfers (ETTracker §4.3). Addresses without a crawled history (beyond the crawl horizon) or "
                          "with saturated probes cannot be candidates.")}}
    write_json(result_path(ctx, "graph", case, "sp_graph_stats.json"), stats)
    ctx.save_timings(case)
    return stats


def _all_sp_graphs(ctx: Context, cases: list[str]) -> tuple[list[dict], dict[str, list[dict]]]:
    import torch

    train, cands = [], {}
    for c in cases:
        p = ctx.paths.graphs / "sp_graphs" / f"{c}.pt"
        if not p.exists():
            raise FileNotFoundError(f"{p} missing — run build-sp-graphs")
        blob = torch.load(p, weights_only=False)
        train += blob["train"]
        cands[c] = blob["candidates"]
    return train, cands


def train_spd(ctx: Context, cases: list[str]) -> dict[str, Any]:
    """Leave-one-case-out training; one checkpoint per held-out case."""
    from .sp.sp_graph import FEATURE_NAMES
    from .sp.spd_gnn import run_loco

    train, _ = _all_sp_graphs(ctx, cases)
    ckpt = Paths.ensure(ctx.paths.checkpoints / "spd_gnn")
    res = run_loco(train, ctx.spd, ckpt, feature_names=FEATURE_NAMES)
    out = Paths.ensure(ctx.paths.result_dir("training"))
    write_json(out / "split_manifest.json", res["manifest"])
    write_json(ckpt / "split_manifest.json", res["manifest"])
    for f in res["folds"]:
        if f.get("status") == "ok":
            pd.DataFrame(f["history"]).to_csv(out / f"history_fold_{f['held_out_case']}.csv", index=False)
    pd.DataFrame(res["predictions"]).to_csv(out / "loco_test_predictions.csv", index=False)
    write_json(out / "leakage_audit.json", res["leakage"])
    slim = {k: v for k, v in res.items() if k not in ("predictions", "manifest", "leakage")}
    slim["folds"] = [{k: v for k, v in f.items() if k != "history"} for f in res["folds"]]
    slim.update({"environment": environment_info(), "config": ctx.spd, "checkpoint_dir": str(ckpt),
                 "feature_schema": list(FEATURE_NAMES)})
    write_json(out / "spd_gnn_training.json", slim)
    return slim


def evaluate_spd(ctx: Context, cases: list[str]) -> dict[str, Any]:
    """Re-evaluate every fold from its saved checkpoint and the split manifest (no retraining)."""
    from .sp.spd_gnn import graph_id, load_model, root_metrics, score_roots, select_device

    train, _ = _all_sp_graphs(ctx, cases)
    out = ctx.paths.result_dir("training")
    manifest = read_json(out / "split_manifest.json")
    trained = read_json(out / "spd_gnn_training.json")
    if not manifest or not trained:
        raise FileNotFoundError("train-spd-gnn has not been run for this run directory")
    by_id = {graph_id(g): g for g in train}
    device = select_device(ctx.spd["inference"].get("device", "auto"))
    folds = []
    stored = {f["held_out_case"]: f for f in trained["folds"] if f.get("status") == "ok"}
    for fold in manifest["folds"]:
        test = [by_id[i] for i in fold["test_ids"] if i in by_id]
        missing = [i for i in fold["test_ids"] if i not in by_id]
        model, blob = load_model(ctx.paths.checkpoints / "spd_gnn" / fold["checkpoint"], device)
        t0 = time.perf_counter()
        p = score_roots(model, test, blob["std_obj"], device)
        y = np.array([int(g["root_label"]) for g in test])
        m = root_metrics(y, p, blob["threshold"])
        prev = stored.get(fold["held_out_case"], {}).get("test", {})
        folds.append({"held_out_case": fold["held_out_case"], "checkpoint": fold["checkpoint"],
                      "split_manifest": "split_manifest.json", "test_ids_in_manifest": len(fold["test_ids"]),
                      "test_ids_missing_now": len(missing), "metrics": m,
                      "reproduces_training_report": prev.get("confusion_matrix") == m.get("confusion_matrix"),
                      "inference_seconds": round(time.perf_counter() - t0, 4)})
    res = {"unit": "root", "folds": folds, "all_reproduced": all(f["reproduces_training_report"] for f in folds),
           "dataset_sha256_manifest": manifest.get("dataset_sha256")}
    write_json(out / "spd_gnn_evaluation.json", res)
    return res


def predict_sp(ctx: Context, cases: list[str]) -> dict[str, Any]:
    """Candidates of case c are classified by the fold model that never saw case c."""
    from .data.reference import load_trackresult, trackresult_path
    from .sp.spd_gnn import predict_with_checkpoint, select_device

    _, cands = _all_sp_graphs(ctx, cases)
    device = select_device(ctx.spd["inference"].get("device", "auto"))
    out = Paths.ensure(ctx.paths.result_dir("training") / "predictions")
    summary = {}
    for c in cases:
        ck = ctx.paths.checkpoints / "spd_gnn" / f"fold_{c}.pt"
        graphs = cands.get(c, [])
        if not ck.exists():
            summary[c] = {"status": "no fold checkpoint (fold skipped)", "candidates": len(graphs)}
            pd.DataFrame(columns=["address", "p_sp", "threshold", "is_sp"]).to_csv(out / f"{c}.csv", index=False)
            continue
        probs, thr = predict_with_checkpoint(ck, graphs, device) if graphs else ({}, 0.5)
        df = pd.DataFrame({"address": list(probs), "p_sp": list(probs.values())})
        df["threshold"] = thr
        df["is_sp"] = (df["p_sp"] >= thr).astype(int) if len(df) else []
        agree = None
        tr = trackresult_path(ctx.paths, c)
        if tr.exists() and len(df):
            ref = load_trackresult(tr)
            ett_sp = {a for a, d in ref.nodes(data=True) if d.get("SPAddress") == 1}
            df["ettracker_sp_label"] = df["address"].isin(ett_sp).astype(int)
            agree = int(((df["is_sp"] == 1) & (df["ettracker_sp_label"] == 1)).sum())
        df.to_csv(out / f"{c}.csv", index=False)
        summary[c] = {"candidates_converted_to_sp_graphs": len(graphs), "predicted_sp": int(df["is_sp"].sum()) if len(df) else 0,
                      "predicted_non_sp": int((df["is_sp"] == 0).sum()) if len(df) else 0,
                      "predicted_sp_agreeing_with_ettracker_sp_label": agree,
                      "independently_verified": None, "model": ck.name, "threshold": thr}
        stats_p = result_path(ctx, "graph", c, "sp_graph_stats.json")
        st = read_json(stats_p, {}) or {}
        st.setdefault("candidate_funnel", {}).update({k: v for k, v in summary[c].items() if k != "model"})
        write_json(stats_p, st)
    write_json(ctx.paths.result_dir("training") / "prediction_summary.json", summary)
    return summary


# ============================================================================ SP2 suspicion
def graph_edges(g: nx.MultiDiGraph) -> pd.DataFrame:
    df = pd.DataFrame([d for _, _, d in g.edges(data=True)])
    if len(df):
        df["value"] = df["value"].astype(float)
        df["timestamp"] = df["timestamp"].astype(int)
        df["is_error"] = 0
    return df


laundernet_edges = graph_edges  # backwards-compatible name


def scoring_edges(ctx: Context, g: nx.MultiDiGraph) -> tuple[pd.DataFrame, dict[str, Any]]:
    """EMDG edges used by the suspicion network.  Edges incident to fan-out dust
    recipients are excluded when `exclude_fanout_from_scoring` (evidence stays in the EMDG)."""
    e = graph_edges(g)
    info = {"edges_total": int(len(e)), "edges_excluded_fanout": 0}
    if ctx.susp.get("exclude_fanout_from_scoring", True) and len(e):
        dust = {a for a, d in g.nodes(data=True) if d.get("role") == "fanout_dust"}
        mask = e["from"].isin(dust) | e["to"].isin(dust)
        info["edges_excluded_fanout"] = int(mask.sum())
        e = e[~mask]
    return e, info


def suspicion_model(ctx: Context, case: str, variant: str = "graphx", **overrides):
    from .scoring.integration import SuspicionConfig, SuspicionModel

    g, _ = load_graph(ctx, variant, case)
    if g.number_of_edges() == 0:
        raise RuntimeError(f"[{case}] {variant} graph has no edges in run '{ctx.paths.run}': rebuild it with "
                           f"`build-graphx --case {case}` (stale or empty run directory?)")
    edges, info = scoring_edges(ctx, g)
    keep_nodes = [a for a, d in g.nodes(data=True) if d.get("role") != "fanout_dust"] \
        if ctx.susp.get("exclude_fanout_from_scoring", True) else list(g.nodes())
    model = SuspicionModel(edges, SuspicionConfig.from_config(ctx.susp, **overrides), nodes=keep_nodes,
                           label=f"{case}/{variant}")
    return g, edges, model, info


def score_suspicion(ctx: Context, case: str, which: str = "integrated", variant: str = "graphx") -> dict[str, Any]:
    """which: topological | temporal | monetary | integrated (thesis SP2). S = GraphX ML set."""
    from .scoring.topological import structural_features

    with ctx.timer(case).stage(f"{variant}_score_{which}"):
        g, _, model, info = suspicion_model(ctx, case, variant)
        heist = ml_addresses(g)
        model.init_state(heist)
        table = model.score_table()
    table["heist"] = table["address"].isin(heist)
    table["role"] = table["address"].map(roles(g))
    out = det_dir(ctx, variant, case)
    cols = {"topological": ["address", "role", "heist", "eta_S", "eta_V", "alpha"],
            "temporal": ["address", "role", "heist", "phi_S", "phi_V", "beta_raw", "n_bursts", "max_burst_intensity",
                         "months_active", "mean_month_score", "beta"],
            "monetary": ["address", "role", "heist", "amount_in_from_S", "amount_in_from_complement",
                         "rating_hist_S", "rating_hist_complement", "bal", "kl", "gamma_raw", "gamma_bound", "gamma"]}
    summary: dict[str, Any] = {"case": case, "variant": variant, "heist_size": len(heist), "network_nodes": model.n,
                               "b": ctx.susp.get("b", 32.0), "scoring_edges": info,
                               "diagnostics": model.diagnostics_summary()}
    if which == "topological":
        sf = structural_features(g, heist)
        t = table[cols["topological"]].copy()
        t["node_degree"] = t["address"].map(sf["node_degree"])
        t["local_clustering"] = t["address"].map(sf["local_clustering"])
        t.to_csv(out / "suspicion_topological.csv", index=False)
        summary.update({k: v for k, v in sf.items() if not isinstance(v, dict)})
    elif which in ("temporal", "monetary"):
        table[cols[which]].to_csv(out / f"suspicion_{which}.csv", index=False)
    else:
        table.to_csv(out / "suspicion_scores.csv", index=False)
        k = max(1, len(heist))
        subsets = {dim: table.sort_values(dim, ascending=False)["address"].head(k).tolist()
                   for dim in ("alpha", "beta", "gamma", "f")}
        write_json(out / "suspicious_subsets.json", subsets)
        for dim in ("alpha", "beta", "gamma", "exp_factor", "f"):
            col = table[dim].astype(float)
            summary[f"{dim}_distribution"] = {
                "min": float(col.min()) if len(col) else None, "max": float(col.max()) if len(col) else None,
                "heist_mean": float(col[table["heist"]].mean()) if table["heist"].any() else None,
                "normal_mean": float(col[~table["heist"]].mean()) if (~table["heist"]).any() else None,
                "quantiles": {str(q): float(col.quantile(q)) for q in (0.5, 0.9, 0.99)} if len(col) else {}}
        summary["g_heist"] = float(table.loc[table["heist"], "f"].sum() / max(len(heist), 1))
    write_json(out / f"suspicion_{which}_summary.json", summary)
    ctx.save_timings(case)
    return summary


# ============================================================================ SP3 dense ranking + flows
def detect_dense(ctx: Context, case: str, variant: str = "graphx") -> dict[str, Any]:
    """Stage 2: dense-subgraph RANKING (never replaces the GraphX set)."""
    from .detection.dense_subgraph import detect_dense_subgraph, subgraph_stats

    g, _, model, info = suspicion_model(ctx, case, variant)
    with ctx.timer(case).stage(f"{variant}_dense_subgraph"):
        res = detect_dense_subgraph(model, record_trajectory=bool(ctx.dense["dense"].get("record_trajectory", True)),
                                    min_size=int(ctx.dense["dense"].get("min_subset_size", 1)), case=case)
    s_star = res["S_star"]
    stats = subgraph_stats(g, s_star)
    out = det_dir(ctx, variant, case)
    # ranking: peel order reversed (the last nodes to be peeled are the most suspicious)
    order = list(reversed(res["peel_order"]))
    rank = {a: i + 1 for i, a in enumerate(order)}
    model.init_state(None)
    rows = [{"address": a, "dense_rank": rank.get(a), "in_S_dense": a in set(s_star),
             "f_in_V": model.f(model.idx[a]), "role": g.nodes[a].get("role", "") if a in g else ""}
            for a in order]
    pd.DataFrame(rows).to_csv(out / "dense_ranking.csv", index=False)
    pd.DataFrame({"address": s_star, "role": [g.nodes[a].get("role", "") for a in s_star]}).to_csv(
        out / "dense_subgraph_nodes.csv", index=False)
    pd.DataFrame({"step": range(len(res["trajectory"])), "g": res["trajectory"]}).to_csv(out / "dense_trajectory.csv", index=False)
    summary = {"case": case, "variant": variant, "suspicious_nodes": len(s_star), "suspicious_edges": stats["edges"],
               "density": stats["density"], "average_degree": stats["average_degree"], "g_best": res["g_best"],
               "initial_size": res["initial_size"], "removed_before_best": res["removed_before_best"],
               "runtime_seconds": res["runtime_seconds"], "dense_subgraphs": 1, "scoring_edges": info,
               "diagnostics": res["diagnostics"]}
    write_json(out / "dense_subgraph.json", summary)
    ctx.save_timings(case)
    return summary


def sp_like(ctx: Context, g: nx.MultiDiGraph, a: str) -> bool:
    """Service providers / non-ML roles that must never be reported as laundering addresses."""
    if ctx.sp.is_sp(a):
        return True
    return a in g and g.nodes[a].get("role") in NON_ML_ROLES


def stage3(ctx: Context, case: str, g: nx.MultiDiGraph, data: CaseData, s_dense: list[str]) -> dict[str, Any]:
    """Max flow from the seeds to S_dense + Algorithm 5 backward search from S_dense (depth-bounded)."""
    from .baselines.denseflow import downstream_network
    from .detection.backward_search import bounded_backward_search
    from .detection.max_flow import trace_laundering_paths

    net = downstream_network(data.transfers)                     # case ETH network, all methods share it
    t0 = time.perf_counter()
    flow = trace_laundering_paths(net, s_dense, data.seeds, ctx.dense)
    t_flow = time.perf_counter() - t0
    bcfg = ctx.dense.get("backward_search", {})
    d_max = int(bcfg.get("max_depth", 1))
    if d_max > int(ctx.graphx.get("max_depth", 1)):
        raise ValueError(f"backward_search.max_depth {d_max} exceeds graphx.max_depth {ctx.graphx.get('max_depth')}")
    t1 = time.perf_counter()
    bw = bounded_backward_search(data.transfers, s_dense, d_max,
                                 ctx.policy.qualifies if bcfg.get("qualifying_only", True) else None)
    t_bw = time.perf_counter() - t1
    a_graphx = ml_addresses(g)
    flow_nodes = set(flow["F"])
    bw_added = set(bw["added"])
    path_candidates = (flow_nodes | bw_added) - a_graphx
    path_added = {a for a in path_candidates if not sp_like(ctx, g, a)}
    return {"flow": flow, "backward": bw, "A_graphx": a_graphx, "S_dense": set(s_dense),
            "maxflow_connected": flow_nodes, "backward_added": bw_added, "path_added": path_added,
            "path_excluded_sp": sorted(path_candidates - path_added), "A_final": a_graphx | path_added,
            "t_flow": t_flow, "t_backward": t_bw}


def trace_flow(ctx: Context, case: str, variant: str = "graphx") -> dict[str, Any]:
    g, _ = load_graph(ctx, variant, case)
    out = det_dir(ctx, variant, case)
    nodes_path = out / "dense_subgraph_nodes.csv"
    if not nodes_path.exists():
        raise FileNotFoundError("run detect-dense-subgraph first")
    s_dense = pd.read_csv(nodes_path)["address"].tolist()
    data = case_data(ctx, case)
    with ctx.timer(case).stage(f"{variant}_maxflow_backward"):
        st = stage3(ctx, case, g, data, s_dense)
    flow, bw = st["flow"], st["backward"]
    ref_b, _ = load_reference_b(ctx.paths, case)
    ranking = pd.read_csv(out / "dense_ranking.csv") if (out / "dense_ranking.csv").exists() else pd.DataFrame()
    rank = dict(zip(ranking.get("address", []), ranking.get("dense_rank", [])))
    role = roles(g)
    prov = []
    for a in sorted(st["A_final"] | st["S_dense"] | st["maxflow_connected"] | st["backward_added"]):
        prov.append({"address": a, "graphx_role": role.get(a, ""), "graphx_detected": a in st["A_graphx"],
                     "dense_rank": rank.get(a), "in_S_dense": a in st["S_dense"],
                     "maxflow_connected": a in st["maxflow_connected"],
                     "backward_added_hop": bw["added"].get(a, {}).get("hop"),
                     "backward_first_tx": bw["added"].get(a, {}).get("first_tx_hash"),
                     "labeled_sp": ctx.sp.category(a) or "", "in_final_set": a in st["A_final"],
                     "independently_verified": (a in ref_b) if ref_b is not None else None})
    pd.DataFrame(prov).to_csv(out / "address_provenance.csv", index=False)
    write_json(out / "max_flow.json", {k: v for k, v in flow.items() if k != "paths"})
    write_json(out / "laundering_paths.json", flow["paths"])
    pd.DataFrame(bw["paths"]).to_csv(out / "backward_search_paths.csv", index=False)
    stage_sets = {"graphx": sorted(st["A_graphx"]), "dense": sorted(a for a in st["S_dense"] if not sp_like(ctx, g, a)),
                  "maxflow_connected": sorted(a for a in st["maxflow_connected"] if not sp_like(ctx, g, a)),
                  "backward_added": sorted(a for a in st["backward_added"] if not sp_like(ctx, g, a)),
                  "path_added": sorted(st["path_added"]), "final": sorted(st["A_final"])}
    write_json(out / "stage_sets.json", stage_sets)
    terminal = sorted(a for a, d in g.nodes(data=True) if truthy(d.get("terminal_sp")))
    seeds = ctx.cases[case]["seeds"]
    final = {
        "case": case, "variant": variant, "graphx_max_depth": int(ctx.graphx.get("max_depth", 1)),
        "backward_search_max_depth": bw["max_depth"], "backward_search_max_hop_reached": bw["max_hop"],
        "original_source_accounts": seeds,
        "graphx_detected_addresses": len(st["A_graphx"]),
        "dense_ranked_suspicious_addresses": len(st["S_dense"]),
        "maxflow_connected_addresses": len(st["maxflow_connected"]),
        "backward_added_addresses": len(st["backward_added"]),
        "path_added_non_sp_addresses": len(st["path_added"]),
        "path_candidates_excluded_as_sp_or_non_ml": len(st["path_excluded_sp"]),
        "final_detected_addresses": len(st["A_final"]),
        "intermediate_laundering_addresses": sorted(st["A_final"] - set(seeds)),
        "detected_service_providers": sorted(sp_addresses(g)),
        "terminal_service_providers": terminal,
        "terminal_service_providers_reached_by_flow": sorted(set(terminal) & st["maxflow_connected"]),
        "max_flow_paths": len(flow["paths"]), "backward_search_transfers": len(bw["paths"]),
        "estimated_illicit_fund_flow_eth": flow["estimated_illicit_flow_eth"],
        "flow_constraint_violations": flow["constraint_violations"],
        "transaction_level_evidence_hashes": sorted({h["tx_hash"] for p in flow["paths"] for h in p["hops"]} |
                                                    {p["tx_hash"] for p in bw["paths"]}),
        "runtime_seconds": {"max_flow": round(st["t_flow"], 4), "backward_search": round(st["t_backward"], 4)},
    }
    write_json(out / "laundernet_final.json", final)
    ctx.save_timings(case)
    return final


def run_laundernet_variant(ctx: Context, case: str, variant: str) -> dict[str, Any]:
    for which in ("topological", "temporal", "monetary", "integrated"):
        score_suspicion(ctx, case, which, variant)
    detect_dense(ctx, case, variant)
    return trace_flow(ctx, case, variant)


# ============================================================================ baselines
def run_baselines(ctx: Context, case: str) -> dict[str, Any]:
    from .baselines.denseflow import run_denseflow
    from .baselines.denseflow_plus import run_denseflow_plus

    data = case_data(ctx, case)
    out = det_dir(ctx, "baselines", case)
    summary = {}
    for name, fn in (("DenseFlow", run_denseflow), ("DenseFlowPlus", run_denseflow_plus)):
        with ctx.timer(case).stage(f"baseline_{name}"):
            res = fn(data.transfers, data.seeds, ctx.susp, ctx.dense, case=case)
        slim = {k: v for k, v in res.items() if k not in ("flow",)}
        slim["estimated_illicit_flow_eth"] = res["flow"]["estimated_illicit_flow_eth"]
        slim["max_flow_paths"] = len(res["flow"]["paths"])
        write_json(out / f"{name.lower()}_result.json", slim)
        write_json(out / f"{name.lower()}_execution_log.json", res["execution_log"])
        summary[name] = {"S_star": len(res["S_star"]), "M": len(res["M"]), "g_best": res["g_best"]}
    ctx.save_timings(case)
    return summary


# ============================================================================ evaluation
def _ml_transactions(transfers: pd.DataFrame, senders: set[str]) -> int:
    t = transfers[transfers["is_error"].astype(int) == 0] if len(transfers) else transfers
    return int(t["from"].isin(senders).sum()) if len(t) else 0


def _graph_counts(g: nx.MultiDiGraph) -> dict[str, int]:
    r = roles(g)
    return {"sp": sum(1 for v in r.values() if v in SP_ROLES), "labeled_sp": sum(1 for v in r.values() if v == "known_sp")}


def method_sets(ctx: Context, case: str) -> dict[str, dict[str, Any]]:
    """Detection set + bookkeeping for every compared method (skips the ones not run)."""
    det = ctx.paths.results / "detection"
    t = ctx.timer(case).records
    timings = read_json(ctx.paths.result_dir("evaluation", case) / "timings.json", {}) or {}
    tm = lambda *keys: round(sum(float((timings.get(k) or {}).get("seconds", 0.0)) for k in keys), 4)
    out: dict[str, dict[str, Any]] = {}
    for kind, name in (("ettracker", "ETTracker"), ("umdg", "UMDG")):
        try:
            g, meta = load_graph(ctx, kind, case)
        except FileNotFoundError:
            continue
        out[name] = {"pred": ml_addresses(g), **_graph_counts(g), "runtime_seconds": tm(f"{kind}_tracking")}
    try:
        gx, meta = load_graph(ctx, "graphx", case)
        out["GraphX"] = {"pred": ml_addresses(gx), **_graph_counts(gx), "runtime_seconds": tm("graphx_tracking")}
    except FileNotFoundError:
        pass
    for variant, name in (("graphx_nospd", "LaunderNet - SPD-GNN"), ("graphx", "LaunderNet")):
        sets = read_json(det / variant / case / "stage_sets.json")
        if not sets:
            continue
        g, _ = load_graph(ctx, variant, case)
        keys = [f"{variant}_tracking", f"{variant}_dense_subgraph", f"{variant}_maxflow_backward"] + \
               [f"{variant}_score_{w}" for w in ("integrated",)]
        out[name] = {"pred": set(sets["final"]), **_graph_counts(g), "runtime_seconds": tm(*keys),
                     "stages": {k: set(v) for k, v in sets.items()}}
    for file, name in (("denseflow_result.json", "DenseFlow"), ("denseflowplus_result.json", "DenseFlow+")):
        r = read_json(det / "baselines" / case / file)
        if r:
            out[name] = {"pred": set(r["M"]), "sp": None, "labeled_sp": None,
                         "runtime_seconds": tm("baseline_DenseFlow" if name == "DenseFlow" else "baseline_DenseFlowPlus")}
    return out


def evaluate_case(ctx: Context, case: str) -> dict[str, Any]:
    from .evaluation.expansion_rate import expansion_rate
    from .evaluation.mcr import MoneyCoverage
    from .evaluation.metrics import universe_metrics

    data = case_data(ctx, case)
    U = input_universe(data)
    truth, gt_source = load_ground_truth(ctx.paths, case, ctx.exp.get("ground_truth", {}).get("source", "ettracker_published"))
    ref_b, ref_b_info = load_reference_b(ctx.paths, case)
    stolen = ctx.cases[case].get("stolen_amount_eth")
    mc = MoneyCoverage(data.transfers, data.seeds, stolen)
    methods = method_sets(ctx, case)
    baseline_name = ctx.exp.get("expansion_baseline", "ETTracker")
    if baseline_name not in methods:
        baseline_name = "UMDG" if "UMDG" in methods else None
    base = methods[baseline_name]["pred"] if baseline_name else set()
    rows, stage_rows = [], []
    for name, m in methods.items():
        um = universe_metrics(m["pred"], truth, U, f"{case}/{name}")
        mcr = mc.evaluate(m["pred"])
        ex = expansion_rate(m["pred"], base, truth, ref_b) if baseline_name and name != baseline_name else {}
        rows.append({"case": case, "method": name, "ml_addresses": len(m["pred"]),
                     "ml_transactions": _ml_transactions(data.transfers, m["pred"]),
                     "sp_addresses": m.get("sp"), "labeled_sp": m.get("labeled_sp"),
                     **{k: um[k] for k in ("tp", "fp", "fn", "precision", "recall_end_to_end", "recall_available",
                                           "f1", "f1_available", "fn_missing_data", "fn_algorithm")},
                     "mcr": mcr["mcr"], "mcr_seed_scope": mcr["mcr_seed_scope"], "A_raw_eth": mcr["A_raw_eth"],
                     "A_unique_eth": mcr["A_unique_eth"], "A_seed_eth": mcr["A_seed_eth"], "A_stolen_eth": mcr["A_stolen_eth"],
                     "expansion_baseline": baseline_name if ex else None,
                     "additional_vs_baseline": ex.get("additional"),
                     "additional_in_reference_A": ex.get("additional_in_reference_A"),
                     "additional_verified": ex.get("additional_verified"),
                     "expansion_rate_verified": ex.get("expansion_rate_verified"),
                     "expansion_rate_unverified": ex.get("expansion_rate_unverified"),
                     "runtime_seconds": m.get("runtime_seconds"),
                     "ground_truth_total": um["ground_truth_total"], "ground_truth_in_input_graph": um["ground_truth_in_input_graph"],
                     "ground_truth_outside_input_graph": um["ground_truth_outside_input_graph"],
                     "ground_truth_source": gt_source, "reference_B_available": ref_b is not None,
                     "crawl_status": crawl_status(ctx, case)})
        for stage, sset in (m.get("stages") or {}).items():
            su = universe_metrics(sset, truth, U, f"{case}/{name}/{stage}")
            stage_rows.append({"case": case, "method": name, "stage": stage, "addresses": len(sset),
                               **{k: su[k] for k in ("tp", "fp", "fn", "precision", "recall_end_to_end", "recall_available",
                                                     "f1", "fn_missing_data", "fn_algorithm")}})
    df = pd.DataFrame(rows)
    out = Paths.ensure(ctx.paths.result_dir("evaluation", case))
    df.to_csv(out / "evaluation.csv", index=False)
    pd.DataFrame(stage_rows).to_csv(out / "stage_evaluation.csv", index=False)
    audit = ground_truth_audit(ctx.paths, case, U)
    write_json(out / "ground_truth_audit.json", audit)
    gx = methods.get("GraphX", {}).get("pred", set())
    fin = methods.get("LaunderNet", {}).get("pred", set())
    bookkeeping = {
        "ground_truth_total": len(truth), "ground_truth_in_input_graph": len(truth & U),
        "ground_truth_outside_input_graph": len(truth - U),
        "graphx_detected_addresses": len(gx), "graphx_true_positives": len(gx & truth),
        "graphx_false_positives": len(gx - truth), "graphx_false_negatives": len(truth - gx),
        "final_detected_addresses": len(fin), "final_true_positives": len(fin & truth),
        "final_false_positives": len(fin - truth), "final_false_negatives": len(truth - fin),
        "fn_missing_input_data": len(truth - U), "universe": "all addresses of the normalized transfers (EOA+internal+token) + seeds",
        "fanout_marked_total": len(_fanout_marked(ctx, case)),
        "fanout_marked_in_reference_A": len(_fanout_marked(ctx, case) & truth),
    }
    write_json(out / "evaluation.json", {"case": case, "rows": rows, "stages": stage_rows, "bookkeeping": bookkeeping,
                                         "ground_truth_source": gt_source, "reference_B": ref_b_info,
                                         "mcr_definition": "min(A_unique, A_seed, A_stolen)/A_stolen; None if A_stolen missing",
                                         "bias_note": ("Reference A is ETTracker's published output; comparisons favour ETTracker.")
                                         if gt_source.startswith("ettracker") else ""})
    return {"case": case, "rows": rows, "stages": stage_rows, "bookkeeping": bookkeeping}


PAPER_NAMES = {"UMDG": "ETTracker-H", "ETTracker": "ETTracker-G", "GraphX": "GraphX-G",
               "LaunderNet - SPD-GNN": "LaunderNet-H", "LaunderNet": "LaunderNet-G",
               "DenseFlow": "DenseFlow", "DenseFlow+": "DenseFlow+"}


def stage_coverage_case(ctx: Context, case: str) -> pd.DataFrame:
    """Placement / layering / integration coverage of every method (see evaluation/stage_coverage.py)."""
    from .evaluation.mcr import MoneyCoverage
    from .evaluation.stage_coverage import StageCoverage

    data = case_data(ctx, case)
    truth, _ = load_ground_truth(ctx.paths, case, ctx.exp.get("ground_truth", {}).get("source", "ettracker_published"))
    try:
        cfg = load_yaml("stages.yaml", ctx.paths.root)
    except FileNotFoundError:
        cfg = {}
    mc = MoneyCoverage(data.transfers, data.seeds)
    sc = StageCoverage(data.transfers, data.seeds, ctx.sp.labels, data.crawled, cfg, mc)
    rows = []
    for name, m in method_sets(ctx, case).items():
        rows.append({"case": case, "method": name, "paper_name": PAPER_NAMES.get(name, name),
                     "detected_addresses": len(m["pred"]), **sc.evaluate(m["pred"], truth)})
    df = pd.DataFrame(rows)
    out = Paths.ensure(ctx.paths.result_dir("evaluation", case))
    df.to_csv(out / "stage_coverage.csv", index=False)
    sc.stage_table().to_csv(out / "stage_map.csv", index=False)
    write_json(out / "stage_profile.json", {"case": case, "addresses_per_stage_in_data": sc.case_profile(),
                                            "rules": sc.cfg})
    return df


def ablation_case(ctx: Context, case: str) -> pd.DataFrame:
    """Experiment C: suspicion-dimension ablation on the dense stage and the final set."""
    from itertools import combinations

    from .detection.dense_subgraph import detect_dense_subgraph
    from .evaluation.metrics import universe_metrics
    from .scoring.integration import SuspicionConfig, SuspicionModel

    data = case_data(ctx, case)
    U = input_universe(data)
    g, _ = load_graph(ctx, "graphx", case)
    edges, _ = scoring_edges(ctx, g)
    truth, _ = load_ground_truth(ctx.paths, case, ctx.exp.get("ground_truth", {}).get("source", "ettracker_published"))
    base = SuspicionConfig.from_config(ctx.susp)
    rows = []
    for k in (3, 2, 1):
        for combo in combinations(("alpha", "beta", "gamma"), k):
            cfg = SuspicionConfig(**{**base.__dict__, "use_alpha": "alpha" in combo, "use_beta": "beta" in combo,
                                     "use_gamma": "gamma" in combo})
            ds = detect_dense_subgraph(SuspicionModel(edges, cfg, label=f"{case}/ablation"), record_trajectory=False, case=case)
            st = stage3(ctx, case, g, data, ds["S_star"])
            dense_ml = {a for a in ds["S_star"] if not sp_like(ctx, g, a)}
            md = universe_metrics(dense_ml, truth, U)
            mf = universe_metrics(st["A_final"], truth, U)
            rows.append({"case": case, "dimensions": "+".join(combo), "n_dims": k, "S_dense": len(ds["S_star"]),
                         "g_best": ds["g_best"], "dense_precision": md["precision"], "dense_recall": md["recall_end_to_end"],
                         "final_addresses": len(st["A_final"]), "final_precision": mf["precision"],
                         "final_recall": mf["recall_end_to_end"], "final_f1": mf["f1"],
                         "range_violations": ds["diagnostics"]["range_violations"]})
    df = pd.DataFrame(rows)
    df.to_csv(result_path(ctx, "evaluation", case, "ablation.csv"), index=False)
    return df


def _fanout_marked(ctx: Context, case: str) -> set[str]:
    """Addresses marked `fanout_dust` in the updated GraphX graph (empty if not built)."""
    try:
        g, _ = load_graph(ctx, "graphx", case)
    except Exception:
        return set()
    return {a for a, d in g.nodes(data=True) if d.get("role") == "fanout_dust"}


def fanout_sensitivity(ctx: Context, case: str) -> pd.DataFrame:
    """Sensitivity of the GraphX fan-out filter (GraphX stage only; LaunderNet configuration otherwise)."""
    from itertools import product

    from .evaluation.metrics import universe_metrics

    data = case_data(ctx, case)
    U = input_universe(data)
    truth, _ = load_ground_truth(ctx.paths, case, ctx.exp.get("ground_truth", {}).get("source", "ettracker_published"))
    grid = ctx.graphx.get("fanout_sensitivity", {})
    preds = load_predictions(ctx, case)
    mode = "spd" if preds is not None else "heuristic"
    settings = [None] + list(product(grid.get("max_recipients_per_hash", [10, 20, 50]),
                                     grid.get("max_recipients_per_source", [100, 200, 1000]),
                                     grid.get("min_leaf_eth", [0.05, 0.1, 0.5]),
                                     grid.get("min_leaf_token_share", [0.0001, 0.001, 0.01])))
    rows = []
    for s in settings:
        fan = FanoutFilter.from_config(ctx.graphx)
        if s is None:
            fan.enabled = False
        else:
            fan.enabled = True
            fan.max_recipients_per_hash, fan.max_recipients_per_source, fan.min_leaf_eth, fan.min_leaf_token_share = s
        track = Trackability(ctx.sp, data.activity, ctx.graphx, mode=mode, predictions=preds,
                             threshold=prediction_threshold(ctx, case))
        g, meta = GraphXTracker(data, ctx.policy, track, int(ctx.graphx.get("max_depth", 1)),
                                int(ctx.graphx.get("max_queue_addresses", 100000)), fan).run()
        annotate_emdg(g, ctx.sp)
        um = universe_metrics(ml_addresses(g), truth, U)
        rows.append({"case": case, "enabled": fan.enabled, "max_recipients_per_hash": s[0] if s else None,
                     "max_recipients_per_source": s[1] if s else None, "min_leaf_eth": s[2] if s else None,
                     "min_leaf_token_share": s[3] if s else None,
                     "marked_recipients": meta["fanout_filter"]["recipients_marked"],
                     "marked_transfers": meta["fanout_filter"]["transfers_to_marked"],
                     "marked_eth_value": meta["fanout_filter"]["eth_value_to_marked"],
                     "graphx_ml_addresses": um["predicted"], "precision": um["precision"],
                     "recall": um["recall_end_to_end"], "f1": um["f1"], "tp": um["tp"],
                     # Reference A addresses hidden by the filter: must be inspected, never silently accepted
                     "marked_in_reference_A": len({x for x, d in g.nodes(data=True)
                                                   if d.get("role") == "fanout_dust"} & truth)})
    df = pd.DataFrame(rows)
    df.to_csv(result_path(ctx, "evaluation", case, "fanout_sensitivity.csv"), index=False)
    return df


# ============================================================================ baseline import
def import_baseline(ctx: Context, source: Path, name: str = "original_experiment") -> dict[str, Any]:
    """Copy an earlier experiment (zip or directory) to results/baseline/<name> without modifying it,
    and extract its headline metrics for the before/after comparison."""
    dest = ctx.paths.root / "results" / "baseline" / name
    if dest.exists():
        raise FileExistsError(f"{dest} already exists - choose another --name; baselines are never overwritten")
    if not (source.is_dir() or (source.is_file() and source.suffix == ".zip")):
        raise FileNotFoundError(f"{source}: not a .zip file or directory (use an absolute path)")
    dest.mkdir(parents=True)
    if source.is_file():
        with zipfile.ZipFile(source) as zf:
            zf.extractall(dest)
    else:
        shutil.copytree(source, dest, dirs_exist_ok=True)
    summary = summarize_baseline(dest)
    write_json(dest.parent / f"{name}_summary.json", summary)
    return summary


def summarize_baseline(root: Path) -> dict[str, Any]:
    out: dict[str, Any] = {"root": str(root), "evaluation_files": [], "dense": {}, "training": {}}
    evals = sorted(root.rglob("evaluation.csv"))
    frames = []
    for f in evals:
        try:
            frames.append(pd.read_csv(f))
            out["evaluation_files"].append(str(f.relative_to(root)))
        except Exception:
            pass
    if frames:
        df = pd.concat(frames, ignore_index=True)
        keep = [c for c in ("case", "method", "precision", "recall", "f1", "mcr", "mcr_uncapped", "tp", "fp", "fn",
                            "truth_in_dataset", "ml_addresses", "ml_transactions", "sp_addresses", "labeled_sp")
                if c in df.columns]
        out["evaluation"] = df[keep].to_dict("records")
    for f in sorted(root.rglob("dense_subgraph.json")):
        d = read_json(f) or {}
        out["dense"][d.get("case", f.parent.name)] = {k: d.get(k) for k in ("g_best", "suspicious_nodes", "density")}
    for f in sorted(root.rglob("spd_gnn_training.json")):
        d = read_json(f) or {}
        out["training"] = {"pos_weight": d.get("pos_weight"), "test_graphs": d.get("test_graphs"),
                           "train_graphs": d.get("train_graphs"), "test_root": (d.get("test") or {}).get("root")}
    for f in sorted(root.rglob("spd_gnn_evaluation.json")):
        d = read_json(f) or {}
        out["training"]["evaluation_root_support"] = (d.get("root") or {}).get("support")
    return out
