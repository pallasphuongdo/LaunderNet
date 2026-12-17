"""SPD-GNN (corrected protocol): architecture, recall-focused weighting, leave-one-case-out,
single split manifest, (case, root) identity, checkpoint reproducibility."""
import io

import numpy as np
import torch

from laundernet.sp.spd_gnn import (LABEL_MAPPING, SPDGNN, graph_id, load_model, recall_focused_loss, root_metrics,
                                   run_loco, score_roots, to_pyg, train_one, tune_threshold)

CASES = ["CaseA", "CaseB", "CaseC"]


def toy_graphs(per_case=24, seed=0, shared_root=True):
    """SP roots carry a feature signal; one SP root address is shared by every case (like Uniswap)."""
    rng = np.random.default_rng(seed)
    out = []
    for c in CASES:
        for i in range(per_case):
            label = int(i % 3 == 0)                     # 1/3 SP roots -> SP is the minority at root level
            k = int(rng.integers(3, 7))
            x = rng.normal(0, 0.3, (k, 31)).astype(np.float32)
            x[0, :5] += 3.0 * label
            root = "0xshared_router" if (shared_root and i == 0) else f"0x{c}_{i}"
            ei = np.array([[j for j in range(1, k)], [0] * (k - 1)], dtype=np.int64)
            out.append({"case": c, "root": root, "nodes": [root] + [f"{c}_{i}_{j}" for j in range(1, k)],
                        "edge_index": ei, "x": x, "y": np.r_[label, rng.integers(0, 2, k - 1)].astype(np.int64),
                        "root_label": label, "truncated": False})
    return out


CFG = {"model": {"in_dim": 31, "hidden_dim": 64, "heads": 4, "out_dim": 32, "dropout": 0.3, "bn_momentum": 0.1},
       "train": {"epochs": 30, "lr": 0.003, "weight_decay": 5e-4, "t0": 10, "t_mult": 2, "grad_clip": 1.0,
                 "recall_alpha": 0.7, "min_pos_weight": 1.0, "threshold_beta": 2.0, "batch_size": 8,
                 "val_fraction": 0.2, "early_stopping_patience": 30, "seed": 1},
       "inference": {"threshold": 0.5, "device": "cpu"}}


def test_architecture_shapes():
    m = SPDGNN()
    gat_layers = [mod for mod in m.modules() if type(mod).__name__ == "GATConv"]
    assert len(gat_layers) == 3 and gat_layers[0].heads == 4 and gat_layers[2].heads == 1
    assert m(torch.randn(5, 31), torch.tensor([[1, 2, 3], [0, 0, 0]])).shape == (5, 2)


def test_label_mapping_and_root_only_supervision():
    assert LABEL_MAPPING[1].startswith("SP")
    g = toy_graphs()[0]
    d = to_pyg(g)
    assert int(d.y[0]) == g["root_label"] and bool((d.y[1:] == -1).all())   # context nodes unlabelled


def test_positive_weight_prioritises_sp_errors():
    y = torch.tensor([1, 1, 0])
    wrong = torch.tensor([[3.0, -3.0], [3.0, -3.0], [3.0, -3.0]])
    assert recall_focused_loss(wrong, y, 3.0, 0.0) > recall_focused_loss(wrong, y, 1.0, 0.0)
    assert recall_focused_loss(wrong, y, 1.0, 0.7) > recall_focused_loss(wrong, y, 1.0, 0.0)
    train = [g for g in toy_graphs() if g["case"] != "CaseC"]
    res = train_one(train[:30], train[30:], CFG, torch.device("cpu"), 1, stream=io.StringIO())
    assert res["train_pos"] < res["train_neg"]
    assert res["pos_weight_raw"] == res["train_neg"] / res["train_pos"] and res["pos_weight"] >= 1.0


def test_threshold_is_tuned_on_validation_scores_only():
    y = np.array([0, 0, 1, 1]); p = np.array([0.1, 0.2, 0.3, 0.9])
    assert tune_threshold(y, p) <= 0.3                     # F2 keeps the 0.3 positive
    assert tune_threshold(np.array([0, 0]), np.array([0.1, 0.2])) == 0.5   # undefined -> fallback


def test_loco_never_uses_held_out_case_and_manifest_is_consistent(tmp_path):
    graphs = toy_graphs()
    res = run_loco(graphs, CFG, tmp_path, stream=io.StringIO())
    folds = res["manifest"]["folds"]
    assert len(folds) == 3
    for f in folds:
        held = f["held_out_case"]
        assert all(not i.startswith(held + ":") for i in f["train_ids"] + f["val_ids"])
        assert all(i.startswith(held + ":") for i in f["test_ids"])
        assert len(f["test_ids"]) == sum(g["case"] == held for g in graphs)          # (case, root) identity
        assert len(set(f["train_ids"]) & set(f["val_ids"])) == 0
    shared = res["leakage"]["sp_roots_shared_with_other_cases"]
    assert all(v["also_root_in_other_cases"] == 1 for v in shared.values())       # the shared router is reported
    ok = [f for f in res["folds"] if f["status"] == "ok"]
    assert all(f["test_address_disjoint"]["support"] == f["test"]["support"] - 1 for f in ok)
    assert res["pooled_test"]["support"] == len(graphs)


def test_checkpoint_reproduces_fold_metrics(tmp_path):
    graphs = toy_graphs()
    res = run_loco(graphs, CFG, tmp_path, stream=io.StringIO())
    by_id = {graph_id(g): g for g in graphs}
    for f, fold in zip(res["folds"], res["manifest"]["folds"]):
        model, blob = load_model(tmp_path / fold["checkpoint"], torch.device("cpu"))
        for key in ("feature_schema", "label_mapping", "standardizer", "threshold", "seed", "fold", "dataset_sha256",
                    "optimizer_state", "train_cfg"):
            assert key in blob
        test = [by_id[i] for i in fold["test_ids"]]
        p = score_roots(model, test, blob["std_obj"], torch.device("cpu"))
        m = root_metrics(np.array([g["root_label"] for g in test]), p, blob["threshold"])
        assert m["confusion_matrix"] == f["test"]["confusion_matrix"]


def test_training_prints_eta_block():
    buf = io.StringIO()
    cfg = {**CFG, "train": {**CFG["train"], "epochs": 3}}
    g = toy_graphs()
    train_one(g[:40], g[40:50], cfg, torch.device("cpu"), 1, stream=buf)
    for key in ("Epoch: 3 / 3", "Train Loss", "Validation Loss", "Average Epoch Time", "Estimated Remaining Time",
                "Estimated Total Training Time", "Early stopping"):
        assert key in buf.getvalue()
