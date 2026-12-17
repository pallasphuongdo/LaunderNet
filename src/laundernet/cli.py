"""LaunderNet command-line interface.

Run `python -m laundernet.cli --help` for the list of commands, and
`python -m laundernet.cli <command> --help` for each command's options.
Every command reads configs/*.yaml from the project root (the current directory,
or --root DIR).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable

from .utils.config import REQUIRED_CASES, Paths, resolve_case_list
from .utils.logging import get_logger

log = get_logger("cli")


def _ctx(args):
    from .pipeline import Context

    return Context.create(Path(args.root).resolve() if args.root else None, getattr(args, "run", None) or "default")


def _cases(args) -> list[str]:
    root = Path(args.root).resolve() if args.root else None
    return resolve_case_list(getattr(args, "case", None), getattr(args, "all_cases", False), root)


def _print(obj: Any) -> None:
    print(json.dumps(obj, indent=2, default=str))


def _per_case(fn: Callable, ctx, cases: list[str], label: str, **kw) -> dict[str, Any]:
    out = {}
    for c in cases:
        log.info("%s: %s", label, c)
        out[c] = fn(ctx, c, **kw)
    return out


# ----------------------------------------------------------------------------- commands
def cmd_check_environment(args) -> int:
    from .utils.timing import environment_info

    info = environment_info()
    _print(info)
    if not info.get("cuda_available"):
        print("\nNOTE: CUDA not available — SPD-GNN will train on CPU (slower). "
              "On the RTX 4090 server install the CUDA build of PyTorch (see README).")
    try:
        _cases(argparse.Namespace(root=args.root, case=None, all_cases=True))
        print(f"\nconfigs/cases.yaml OK: exactly the seven RQ1 cases: {', '.join(REQUIRED_CASES)}")
    except Exception as exc:  # pragma: no cover
        print(f"\nconfigs/cases.yaml INVALID: {exc}")
        return 1
    return 0


def cmd_fetch_references(args) -> int:
    from .data.reference import fetch_references

    ctx = _ctx(args)
    _print(fetch_references(ctx.paths, Path(args.from_dir) if args.from_dir else None, args.force))
    return 0


def cmd_build_sp_dataset(args) -> int:
    from .sp.label_fusion import build_sp_dataset

    ctx = _ctx(args)
    ett = ctx.paths.reference / "ettracker" / "SP-Dataset.zip"
    _print(build_sp_dataset(ctx.paths.labels, ett if ett.exists() else None))
    return 0


def cmd_derive_seeds(args) -> int:
    from .data.reference import derive_seed, load_trackresult, trackresult_path

    ctx = _ctx(args)
    out = {}
    for c in _cases(args):
        seed, ts = derive_seed(load_trackresult(trackresult_path(ctx.paths, c)))
        configured = ctx.cases[c]["seeds"]
        out[c] = {"derived_seed": seed, "start_timestamp": ts, "configured_seeds": configured,
                  "matches_config": seed in configured and ts == ctx.cases[c]["start_timestamp"]}
    _print(out)
    return 0


def cmd_build_ground_truth(args) -> int:
    from .data.reference import build_ground_truth

    ctx = _ctx(args)
    _print({c: build_ground_truth(ctx.paths, c) for c in _cases(args)})
    return 0


def cmd_fetch(args) -> int:
    from .pipeline import fetch

    ctx = _ctx(args)
    reports = {c: fetch(ctx, c, resume=args.resume or not args.restart) for c in _cases(args)}
    _print({c: {k: r[k] for k in ("final_status", "addresses_crawled", "external_transactions",
                                  "internal_transactions", "token_transfers", "failed_requests", "problems")}
            for c, r in reports.items()})
    return 0 if all(r["final_status"] != "FAILED" for r in reports.values()) else 2


def cmd_validate_data(args) -> int:
    from .pipeline import validate

    ctx = _ctx(args)
    reps = {c: validate(ctx, c) for c in _cases(args)}
    _print({c: {"final_status": r["final_status"], "problems": r["problems"]} for c, r in reps.items()})
    return 0 if all(r["final_status"] == "COMPLETE" for r in reps.values()) else 3


def cmd_check_processed(args) -> int:
    from .pipeline import InputDataError, verify_processed

    ctx, out, bad = _ctx(args), {}, 0
    for c in _cases(args):
        try:
            r = verify_processed(ctx, c)
            out[c] = {"status": "OK", "transfers": r["transfers"], "raw_crawl_status": r["raw_crawl_status"],
                      "transfers_sha256": r["files"]["transfers.csv.gz"]["sha256"]}
        except InputDataError as e:
            out[c], bad = {"status": "BROKEN", "problem": str(e)}, bad + 1
    _print(out)
    return 5 if bad else 0


def cmd_normalize(args) -> int:
    from .pipeline import normalize

    _print(_per_case(normalize, _ctx(args), _cases(args), "normalize"))
    return 0


def cmd_build_umdg(args) -> int:
    from .pipeline import build_umdg

    ctx = _ctx(args)
    out = {}
    for c in _cases(args):
        out[c] = {"UMDG": build_umdg(ctx, c, False)["summary"]}
        if args.with_spd:
            out[c]["ETTracker"] = build_umdg(ctx, c, True)["summary"]
    _print(out)
    return 0


def cmd_build_graphx(args) -> int:
    from .pipeline import build_graphx

    res = _per_case(build_graphx, _ctx(args), _cases(args), "build-graphx", mode=args.mode)
    _print({c: {k: {"summary": v["summary"], "hops": v["hops"], "fanout_filter": v["fanout_filter"]} for k, v in m.items()}
            for c, m in res.items()})
    return 0


def cmd_build_sp_graphs(args) -> int:
    from .pipeline import build_sp_graphs

    _print(_per_case(build_sp_graphs, _ctx(args), _cases(args), "build-sp-graphs"))
    return 0


def _all_or_selected(args) -> list[str]:
    return _cases(args) if (args.case or args.all_cases) else list(REQUIRED_CASES)


def cmd_train_spd_gnn(args) -> int:
    from .pipeline import train_spd

    res = train_spd(_ctx(args), _all_or_selected(args))
    _print({"folds": [{k: f.get(k) for k in ("held_out_case", "status", "test", "threshold", "pos_weight_raw",
                                             "pos_weight_used", "training_seconds")} for f in res["folds"]],
            "pooled_test": res["pooled_test"], "macro_test": res["macro_test"], "checkpoint_dir": res["checkpoint_dir"]})
    return 0


def cmd_evaluate_spd_gnn(args) -> int:
    from .pipeline import evaluate_spd

    res = evaluate_spd(_ctx(args), _all_or_selected(args))
    _print(res)
    return 0 if res["all_reproduced"] else 4


def cmd_predict_sp(args) -> int:
    from .pipeline import predict_sp

    _print(predict_sp(_ctx(args), _all_or_selected(args)))
    return 0


def _score(which: str):
    def run(args) -> int:
        from .pipeline import score_suspicion

        _print(_per_case(score_suspicion, _ctx(args), _cases(args), f"score-{which}", which=which, variant=args.variant))
        return 0
    return run


def cmd_detect_dense(args) -> int:
    from .pipeline import detect_dense

    _print(_per_case(detect_dense, _ctx(args), _cases(args), "detect-dense-subgraph", variant=args.variant))
    return 0


def cmd_trace_max_flow(args) -> int:
    from .pipeline import trace_flow

    res = _per_case(trace_flow, _ctx(args), _cases(args), "trace-max-flow", variant=args.variant)
    _print({c: {k: (len(v) if isinstance(v, list) else v) for k, v in r.items()} for c, r in res.items()})
    return 0


def cmd_run_laundernet(args) -> int:
    """Complete corrected LaunderNet pipeline on fetched data (incl. the no-SPD-GNN ablation)."""
    from . import pipeline as P

    ctx = _ctx(args)
    cases = _cases(args)
    provenance = {}
    for c in cases:                       # verify every case's input BEFORE any work starts
        if args.skip_normalize:
            provenance[c] = P.verify_processed(ctx, c)
        else:
            provenance[c] = {"case": c, "source": "re-normalized from verified raw crawl"}
    for c in cases:
        if not args.skip_normalize:
            P.normalize(ctx, c)
            provenance[c].update(P.verify_processed(ctx, c), source="re-normalized from verified raw crawl")
    P.write_json(ctx.paths.results / "input_provenance.json", provenance)
    for c in cases:
        P.build_graphx(ctx, c, mode="initial")
        P.build_sp_graphs(ctx, c)
    trained = False
    if not args.skip_gnn:
        try:
            P.train_spd(ctx, cases)
            P.evaluate_spd(ctx, cases)
            P.predict_sp(ctx, cases)
            trained = True
        except ValueError as exc:
            log.warning("SPD-GNN not trained (%s); the LaunderNet variant cannot use SPD-GNN feedback", exc)
    for c in cases:
        P.build_graphx(ctx, c, mode="nospd")
        P.run_laundernet_variant(ctx, c, "graphx_nospd")
        if trained:
            P.build_graphx(ctx, c, mode="updated")
            P.run_laundernet_variant(ctx, c, "graphx")
    _print({"run_directory": str(ctx.paths.results), "spd_gnn_trained": trained,
            "variants": ["graphx_nospd"] + (["graphx"] if trained else [])})
    return 0


def cmd_stage_coverage(args) -> int:
    """Placement / layering / integration coverage for every method and case, plus a summary."""
    import pandas as pd
    from .evaluation.stage_coverage import summarize
    from .pipeline import stage_coverage_case, write_json

    ctx = _ctx(args)
    frames = [stage_coverage_case(ctx, c) for c in _cases(args)]
    allr = pd.concat(frames, ignore_index=True)
    out = ctx.paths.results / "reports"
    out.mkdir(parents=True, exist_ok=True)
    allr.to_csv(out / "stage_coverage_all_cases.csv", index=False)
    summ = summarize(allr)
    summ.insert(1, "paper_name", summ["method"].map(dict(zip(allr["method"], allr["paper_name"]))))
    summ.to_csv(out / "stage_coverage_summary.csv", index=False)
    _print(summ[["paper_name", "cases", "cases_all_three_stages", "cases_placement", "cases_layering",
                 "cases_integration", "mean_coverage_vs_reference"]].to_dict(orient="records"))
    return 0


def cmd_stage_mcr(args) -> int:
    """Money-weighted MCR per laundering stage (placement / layering / integration)."""
    import pandas as pd
    from .evaluation import stage_mcr_inputs as I
    from .evaluation.stage_mcr import StageMCR, flatten, summarize_stage_mcr

    ctx = _ctx(args)
    labels, unmapped = I.sp_labels(ctx)
    if unmapped:
        log.warning("SP categories without a stage (treated as layering): %s — add them to "
                    "SP_CATEGORY_STAGE in evaluation/stage_mcr.py", unmapped)
    rows = []
    for c in _cases(args):
        log.info("stage-mcr: %s", c)
        sm = StageMCR(I.transfers(ctx, c), I.seeds(ctx, c), I.truth(ctx, c), labels,
                      start_time=I.start_time(ctx, c), time_col=I.TIME_COL, hash_col=I.HASH_COL)
        for method, pred in I.predictions(ctx, c).items():
            for credit in ("node", "edge"):
                rows.append(flatten(c, method, sm.evaluate(pred, credit=credit)))
    allr = pd.DataFrame(rows)
    out = ctx.paths.results / "reports"
    out.mkdir(parents=True, exist_ok=True)
    allr.to_csv(out / "stage_mcr_all_cases.csv", index=False)
    summ = summarize_stage_mcr(allr)
    summ.to_csv(out / "stage_mcr_summary.csv", index=False)
    _print(summ.round(4).to_dict(orient="records"))
    return 0


def cmd_run_ettracker(args) -> int:
    args.with_spd = True
    return cmd_build_umdg(args)


def cmd_run_baselines(args) -> int:
    from .pipeline import run_baselines

    _print(_per_case(run_baselines, _ctx(args), _cases(args), "run-baselines"))
    return 0


def cmd_compare(args) -> int:
    from .pipeline import ablation_case, evaluate_case

    ctx = _ctx(args)
    out = {}
    for c in _cases(args):
        out[c] = evaluate_case(ctx, c)
        if not args.no_ablation:
            ablation_case(ctx, c)
    _print({c: {"bookkeeping": r["bookkeeping"],
                "methods": [{k: row[k] for k in ("method", "precision", "recall_end_to_end", "f1", "mcr", "ml_addresses")}
                            for row in r["rows"]]} for c, r in out.items()})
    return 0


def cmd_fanout_sensitivity(args) -> int:
    from .pipeline import fanout_sensitivity

    ctx = _ctx(args)
    for c in _cases(args):
        df = fanout_sensitivity(ctx, c)
        print(df.to_string(index=False))
    return 0


def cmd_gt_audit(args) -> int:
    from .pipeline import case_data, ground_truth_audit, input_universe

    ctx = _ctx(args)
    out = {}
    for c in _cases(args):
        try:
            U = input_universe(case_data(ctx, c))
        except FileNotFoundError:
            U = None
        out[c] = ground_truth_audit(ctx.paths, c, U)
    _print(out)
    return 0


def cmd_import_baseline(args) -> int:
    from .pipeline import import_baseline

    _print(import_baseline(_ctx(args), Path(args.source).resolve(), args.name))
    return 0


def cmd_audit_baseline(args) -> int:
    from .evaluation.baseline_audit import audit, write_report

    ctx = _ctx(args)
    root = ctx.paths.root / "results" / "baseline" / args.baseline
    if not root.exists():
        print(f"{root} not found: run `import-baseline --source <zip> --name {args.baseline}` first")
        return 2
    print("report:", write_report(audit(root, ctx.cases), ctx.paths.root, args.baseline))
    return 0


def cmd_report_rq1(args) -> int:
    import shutil

    from .evaluation.rq1_report import build_report

    ctx = _ctx(args)
    base = ctx.paths.root / "results" / "baseline" / f"{args.baseline}_summary.json"
    path = build_report(ctx.paths.results, ctx.paths.root, _cases(args), base if base.exists() else None)
    top = Paths.ensure(ctx.paths.reports) / "rq1_experimental_evaluation.md"
    shutil.copyfile(path, top)
    print(f"report: {path}\ncopied to: {top}")
    return 0


def cmd_report(args) -> int:
    """Figures for the run directory (tables: report-rq1)."""
    import pandas as pd

    from .evaluation import reporting as R
    from .pipeline import load_graph
    from .utils.timing import read_json

    ctx = _ctx(args)
    cases = _cases(args)
    fig = ctx.paths.results / "figures"
    frames = [pd.read_csv(p) for c in cases if (p := ctx.paths.result_dir("evaluation", c) / "evaluation.csv").exists()]
    if frames:
        df = pd.concat(frames, ignore_index=True)
        for metric in ("precision", "recall_end_to_end", "f1", "mcr_seed_scope"):
            R.performance_comparison(df, fig / f"13_performance_{metric}.png", metric)
    sp_counts = {}
    for c in cases:
        cf = fig / c
        try:
            gx, _ = load_graph(ctx, "graphx", c)
            R.draw_flow_graph(gx, cf / "01_graphx_fund_flow.png", f"{c}: GraphX fund-flow network")
            R.draw_flow_graph(gx, cf / "02_emdg_transaction_graph.png", f"{c}: EMDG (edges by transfer type)",
                              color_by="edge_type")
            cats: dict[str, int] = {}
            for _, d in gx.nodes(data=True):
                if d.get("role") == "known_sp" and d.get("sp_category"):
                    cats[d["sp_category"]] = cats.get(d["sp_category"], 0) + 1
            sp_counts[c] = cats
            gu, _ = load_graph(ctx, "umdg", c)
            R.draw_flow_graph(gu, cf / "03_umdg_baseline.png", f"{c}: ETTracker UMDG baseline")
        except FileNotFoundError as exc:
            log.warning("%s: %s", c, exc)
        det = ctx.paths.results / "detection" / "graphx" / c
        sc = det / "suspicion_scores.csv"
        if sc.exists():
            t = pd.read_csv(sc)
            for i, (dim, name) in enumerate((("alpha", "Topological"), ("beta", "Temporal"),
                                             ("gamma", "Monetary"), ("f", "Integrated"))):
                R.hist_by_group(t[dim], t["heist"].astype(bool), cf / f"{7 + i:02d}_{name.lower()}_distribution.png",
                                f"{c}: {name} suspicion", dim if dim != "f" else "f_i(S)")
        tr = det / "dense_trajectory.csv"
        if tr.exists():
            R.trajectory(pd.read_csv(tr), cf / "11b_peeling_trajectory.png", f"{c}: g(S) during peeling")
        dn = det / "dense_subgraph_nodes.csv"
        if dn.exists():
            try:
                gx, _ = load_graph(ctx, "graphx", c)
                nodes = set(pd.read_csv(dn)["address"])
                R.draw_flow_graph(gx.subgraph(nodes), cf / "11_dense_subgraph.png", f"{c}: dense suspicious subgraph S*")
            except FileNotFoundError:
                pass
        paths = read_json(det / "laundering_paths.json")
        if paths is not None:
            R.draw_paths(paths, cf / "12_max_flow_paths.png", f"{c}: maximum-flow laundering paths")
    if sp_counts:
        R.sp_distribution(sp_counts, fig / "04_sp_distribution.png")
    for hist in sorted((ctx.paths.result_dir("training")).glob("history_fold_*.csv")):
        R.training_curves(pd.read_csv(hist), fig / f"05_spd_gnn_curves_{hist.stem.replace('history_fold_', '')}.png")
    tr = read_json(ctx.paths.result_dir("training") / "spd_gnn_training.json")
    if tr and (tr.get("pooled_test") or {}).get("confusion_matrix"):
        R.confusion(tr["pooled_test"]["confusion_matrix"], fig / "06_spd_gnn_confusion_matrix.png",
                    "SPD-GNN (pooled held-out folds)")
    print(f"figures: {fig}")
    return 0


# ----------------------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m laundernet.cli", description="LaunderNet RQ1 pipeline")
    p.add_argument("--root", help="project root containing configs/ (default: current directory)")
    p.add_argument("--run", help="run directory under results/ for all derived outputs "
                                 "(default: experiment.yaml default_run; 'legacy' = old layout)")
    sub = p.add_subparsers(dest="command", required=True)

    def add(name: str, fn: Callable, help_: str, cases: bool = True, variant: bool = False) -> argparse.ArgumentParser:
        sp = sub.add_parser(name, help=help_, description=help_)
        if cases:
            sp.add_argument("--case", choices=REQUIRED_CASES, help="one case")
            sp.add_argument("--all-cases", action="store_true", help="all seven cases")
        if variant:
            sp.add_argument("--variant", choices=["graphx", "graphx_nospd"], default="graphx",
                            help="graphx = LaunderNet (with SPD-GNN); graphx_nospd = ablation without SPD-GNN")
        sp.set_defaults(func=fn)
        return sp

    add("check-environment", cmd_check_environment, "Print software/GPU info and validate cases.yaml", cases=False)
    s = add("fetch-references", cmd_fetch_references, "Download ETTracker SP-Dataset and TrackResult graphs", cases=False)
    s.add_argument("--from-dir", help="copy from a local ETTracker clone instead of downloading")
    s.add_argument("--force", action="store_true")
    add("build-sp-dataset", cmd_build_sp_dataset, "Build data/labels/sp_dataset.csv.gz with Formula 3", cases=False)
    add("derive-seeds", cmd_derive_seeds, "Re-derive case seeds from ETTracker TrackResult graphs")
    add("build-ground-truth", cmd_build_ground_truth, "Write Reference A (ETTracker published ML addresses)")
    add("gt-audit", cmd_gt_audit, "Audit Reference A / Reference B labels and their coverage of the input data")
    s = add("fetch", cmd_fetch, "Crawl Etherscan (free API) for the selected cases")
    s.add_argument("--resume", action="store_true", help="resume from checkpoint (default behaviour)")
    s.add_argument("--restart", action="store_true", help="ignore the checkpoint (cached answers are still reused)")
    add("validate-data", cmd_validate_data, "Re-check crawl completeness and rewrite crawl_report.json")
    add("check-processed", cmd_check_processed, "Verify data/processed tables are complete and readable (read-only)")
    add("normalize", cmd_normalize, "Normalize raw Etherscan records into the shared transfer table")
    s = add("build-umdg", cmd_build_umdg, "UMDG baseline (w/o SPD-GNN); --with-spd also builds ETTracker (with SPD-GNN)")
    s.add_argument("--with-spd", action="store_true")
    s = add("build-graphx", cmd_build_graphx, "GraphX (Alg. 1) + EMDG with the fan-out filter")
    s.add_argument("--mode", choices=["auto", "initial", "updated", "nospd"], default="auto",
                   help="initial = heuristic isTrackable; updated = SPD-GNN feedback; nospd = ablation; auto = all possible")
    add("build-sp-graphs", cmd_build_sp_graphs, "SP-Graphs (training + candidates) from initial GraphX")
    add("train-spd-gnn", cmd_train_spd_gnn, "Leave-one-case-out SPD-GNN training (one checkpoint per held-out case)")
    add("evaluate-spd-gnn", cmd_evaluate_spd_gnn, "Re-evaluate every fold from checkpoints + split manifest")
    add("predict-sp", cmd_predict_sp, "Classify candidates of each case with the fold model that excluded that case")
    add("score-topological", _score("topological"), "Topological suspicion α (Eq. 1)", variant=True)
    add("score-temporal", _score("temporal"), "Temporal suspicion β (Eqs. 2-4)", variant=True)
    add("score-monetary", _score("monetary"), "Monetary suspicion γ (Eq. 5)", variant=True)
    add("integrate-scores", _score("integrated"), "Integrated suspicion f (Eqs. 6-7), ranking, subsets", variant=True)
    add("detect-dense-subgraph", cmd_detect_dense, "Dense-subgraph ranking (Alg. 2)", variant=True)
    add("trace-max-flow", cmd_trace_max_flow, "Max flow (Alg. 3) + bounded backward search (Alg. 5) + final output",
        variant=True)
    s = add("run-laundernet", cmd_run_laundernet, "Complete corrected LaunderNet pipeline incl. the no-SPD-GNN ablation")
    s.add_argument("--skip-normalize", action="store_true",
                   help="use the existing data/processed tables (verified + checksummed) instead of re-normalizing raw data")
    s.add_argument("--skip-gnn", action="store_true", help="do not train SPD-GNN (only the ablation variant is produced)")
    add("run-ettracker", cmd_run_ettracker, "UMDG (w/o SPD-GNN) and ETTracker (with SPD-GNN) baselines")
    add("run-baselines", cmd_run_baselines, "DenseFlow and DenseFlow+ baselines (separate execution logs)")
    s = add("compare", cmd_compare, "Evaluate all methods (P/R/F1/MCR/expansion) + dimension ablation; stages: see stage-coverage / stage-mcr")
    s.add_argument("--no-ablation", action="store_true")
    add("stage-coverage", cmd_stage_coverage, "Placement/layering/integration coverage of every method")
    add("stage-mcr", cmd_stage_mcr, "Money-weighted MCR per laundering stage (placement/layering/integration)")
    add("fanout-sensitivity", cmd_fanout_sensitivity, "Sensitivity analysis of the GraphX fan-out filter")
    s = add("import-baseline", cmd_import_baseline, "Copy an earlier result zip/dir to results/baseline/ (read-only use)",
            cases=False)
    s.add_argument("--source", required=True, help="zip file or directory of the earlier experiment")
    s.add_argument("--name", default="original_experiment")
    s = add("audit-baseline", cmd_audit_baseline, "Diagnose an imported earlier experiment -> reports/baseline_audit.md",
            cases=False)
    s.add_argument("--baseline", default="original_experiment", help="name given to import-baseline")
    s = add("report-rq1", cmd_report_rq1, "Write reports/rq1_experimental_evaluation.md from the run's result files")
    s.add_argument("--baseline", default="original_experiment", help="name given to import-baseline")
    add("report", cmd_report, "Draw all figures for the run directory")
    return p


def main(argv: list[str] | None = None) -> int:
    from .pipeline import InputDataError

    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args) or 0)
    except InputDataError as e:
        print(f"\nINPUT DATA ERROR: {e}\nNothing was overwritten.", file=sys.stderr)
        return 5


if __name__ == "__main__":
    sys.exit(main())
