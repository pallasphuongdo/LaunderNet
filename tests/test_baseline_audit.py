"""audit-baseline reads an earlier archive layout and reports the pre-correction symptoms."""
import json

import pandas as pd

from laundernet.evaluation.baseline_audit import audit, write_report

CASE = "CaseA"


def fake_archive(root):
    a = root / "result max depth 1"
    for d in ("detection", "graph", "evaluation"):
        (a / d / CASE).mkdir(parents=True)
    (a / "crawling").mkdir()
    (a / "training").mkdir()
    pd.DataFrame([{"case": CASE, "method": "ETTracker", "precision": 0.8, "recall": 0.3, "tp": 20,
                   "truth_in_dataset": 14, "mcr_uncapped": 795.8}]).to_csv(a / "evaluation" / "all_cases_evaluation.csv",
                                                                           index=False)
    (a / "detection" / CASE / "dense_subgraph.json").write_text(json.dumps({"g_best": 3e10, "suspicious_nodes": 8}))
    pd.DataFrame({"phi_S": [-1.0, 2.0], "phi_V": [-5.0, 3.0], "bal": [0.5, 0.1], "kl": [2.8, 0.1],
                  "gamma_raw": [0.06, 0.01], "gamma_norm_divisor": [0.064, 0.064], "f": [7.0, 0.1]}) \
        .to_csv(a / "detection" / CASE / "suspicion_scores.csv", index=False)
    pd.DataFrame({"step": [0, 1, 2], "g": [3.0, 9e4, 1e-3]}).to_csv(a / "detection" / CASE / "dense_trajectory.csv",
                                                                   index=False)
    for n in ("denseflow_result.json", "denseflowplus_result.json"):
        (a / "detection" / CASE / n).write_text(json.dumps({"S_star": ["x", "y"], "M": ["x"], "g_best": 1e17}))
    (a / "graph" / CASE / "graphx_stats.json").write_text(json.dumps(
        {"max_depth": 2, "stats": {"processed_addresses": 6, "dequeued_without_history": 19}, "nodes": 50}))
    (a / "crawling" / f"{CASE}_crawl_report.json").write_text(json.dumps({"max_depth": 1, "final_status": "COMPLETE"}))
    (a / "training" / "spd_gnn_training.json").write_text(json.dumps(
        {"pos_weight": 0.31, "train_nodes_pos": 56675, "train_nodes_neg": 17451,
         "test": {"root": {"support": 1917, "positives": 94}},
         "split_roots": {"train": ["r1", "r2"], "val": ["r3"], "test": ["r1", "r4"]}}))
    (a / "training" / "spd_gnn_evaluation.json").write_text(json.dumps({"root": {"support": 1958, "positives": 130}}))


def test_audit_reports_pre_correction_symptoms(tmp_path):
    fake_archive(tmp_path / "arch")
    a = audit(tmp_path / "arch", [CASE])
    c = a["cases"][CASE]
    assert c["graphx_config_max_depth"] == 2 and c["crawl_max_depth"] == 1 and c["graphx_skipped_depth"] == 0
    assert c["gamma_reachable_estimate"] > 1                    # γ could leave [0,1] once the complement fills
    assert c["phi_V_negative_nodes"] == 1 and c["g_max_step"] == 1
    assert c["denseflow_S_equal"] and c["denseflow_M_equal"]
    sp = a["spd_gnn"]
    assert sp["pos_weight"] < 1 < sp["root_level_pos_weight_test_estimate"]
    assert sp["test_roots_also_in_train_list"] == 1 and sp["evaluation_roots"] - sp["training_test_roots"] == 41
    p = write_report(a, tmp_path, "orig")
    assert "Bug 6" in p.read_text() and (tmp_path / "reports" / "baseline_audit.json").exists()
