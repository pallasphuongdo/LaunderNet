"""SPD-GNN — Service Provider Detector GNN (ETTracker Table 3, thesis RP1 SP1).

Architecture (ETTracker Table 3):
  Linear 31→64 + ReLU + Dropout 0.3
  GATConv 64→64 (16 × 4 heads, dropout 0.3) + BatchNorm(momentum 0.1) + ELU + skip
  GATConv 64→64 (16 × 4 heads, dropout 0.3) + BatchNorm(momentum 0.1) + ELU + skip
  GATConv 64→32 (1 head)
  Linear 32→2 (Kaiming init)

Corrected training protocol (Bug 6, reports/implementation_audit.md)
-------------------------------------------------------------------
* Label mapping: 1 = SP (positive), 0 = non-SP / ML (negative).
* Supervision unit = the ROOT of each SP-Graph (the address being classified);
  the other nodes are unlabelled context.  Node-level supervision counted
  popular SPs (Uniswap, WETH, …) once per SP-Graph they appear in, which made
  SP the node majority and produced pos_weight = n_neg/n_pos ≈ 0.31 (< 1, i.e.
  positive errors were DOWN-weighted).
* Class weight from the TRAINING part of each fold only:
      w_SP = max(n_neg_roots / n_pos_roots, min_pos_weight)   (min_pos_weight = 1)
  so SP errors are never down-weighted; plus the recall term α·mean[y(1−ŷ)²].
* Leave-one-case-out CV: train on 6 cases, validation split drawn from the
  training-side cases only, test on the held-out case.  Feature standardisation
  is fitted on the training part; the decision threshold is tuned on validation
  (max F_β, β = 2, recall-weighted).  Held-out labels are never used for model
  selection.
* Graph identity is (case, root): the old evaluation selected test graphs by
  root ADDRESS, so an SP root shared by several cases pulled in the other
  cases' graphs (1,917 vs 1,958).  One manifest now defines every split.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GATConv

from ..utils.logging import get_logger
from ..utils.progress import EpochETA
from ..utils.timing import fmt_hms

log = get_logger("spd_gnn")

LABEL_MAPPING = {0: "non-SP (ML address)", 1: "SP (service provider)"}


class SPDGNN(nn.Module):
    def __init__(self, in_dim: int = 31, hidden_dim: int = 64, heads: int = 4, out_dim: int = 32,
                 dropout: float = 0.3, bn_momentum: float = 0.1):
        super().__init__()
        assert hidden_dim % heads == 0
        self.inp = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout))
        self.gat1 = GATConv(hidden_dim, hidden_dim // heads, heads=heads, dropout=dropout)
        self.bn1 = nn.BatchNorm1d(hidden_dim, momentum=bn_momentum)
        self.gat2 = GATConv(hidden_dim, hidden_dim // heads, heads=heads, dropout=dropout)
        self.bn2 = nn.BatchNorm1d(hidden_dim, momentum=bn_momentum)
        self.gat_out = GATConv(hidden_dim, out_dim, heads=1, dropout=dropout)
        self.cls = nn.Linear(out_dim, 2)
        nn.init.kaiming_normal_(self.cls.weight, nonlinearity="linear")
        nn.init.zeros_(self.cls.bias)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = self.inp(x)
        h = h + F.elu(self.bn1(self.gat1(h, edge_index)))     # skip connection
        h = h + F.elu(self.bn2(self.gat2(h, edge_index)))     # skip connection
        h = F.elu(self.gat_out(h, edge_index))
        return self.cls(h)


def recall_focused_loss(logits: torch.Tensor, y: torch.Tensor, pos_weight: float, alpha: float) -> torch.Tensor:
    """Eq. (4) weighted CE (weight w_SP on class 1) + Eq. (5) α·mean[y(1−ŷ)²]."""
    w = torch.tensor([1.0, float(pos_weight)], device=logits.device)
    ce = F.cross_entropy(logits, y, weight=w)
    p_sp = torch.softmax(logits, dim=1)[:, 1]
    penalty = (y.float() * (1.0 - p_sp) ** 2).mean()
    return ce + alpha * penalty


def graph_id(g: dict[str, Any]) -> str:
    return f"{g['case']}:{g['root']}"


# ----------------------------------------------------------------------------- data
class Standardizer:
    """Per-feature mean/std fitted on training-fold node features only."""

    def __init__(self, mean: np.ndarray | None = None, std: np.ndarray | None = None):
        self.mean, self.std = mean, std

    def fit(self, graphs: list[dict[str, Any]]) -> "Standardizer":
        x = np.concatenate([g["x"] for g in graphs]).astype(np.float64)
        self.mean = x.mean(0)
        self.std = np.maximum(x.std(0), 1e-6)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.mean) / self.std).astype(np.float32)

    def to_dict(self) -> dict[str, list[float]]:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_dict(cls, d: dict[str, list[float]]) -> "Standardizer":
        return cls(np.asarray(d["mean"]), np.asarray(d["std"]))


def to_pyg(gr: dict[str, Any], std: Standardizer | None = None) -> Data:
    """Root-level supervision: y[0] = root label, all other nodes −1 (unlabelled context)."""
    x = gr["x"] if std is None else std.transform(gr["x"])
    y = np.full(len(gr["nodes"]), -1, dtype=np.int64)
    y[0] = int(gr["root_label"])
    d = Data(x=torch.as_tensor(x, dtype=torch.float32), edge_index=torch.as_tensor(gr["edge_index"], dtype=torch.long),
             y=torch.as_tensor(y, dtype=torch.long))
    d.root_label = torch.tensor([int(gr["root_label"])], dtype=torch.long)
    return d


def select_device(pref: str = "auto") -> torch.device:
    if pref == "cpu":
        return torch.device("cpu")
    if pref in ("auto", "cuda") and torch.cuda.is_available():
        return torch.device("cuda")
    if pref == "cuda":
        log.warning("CUDA requested but not available; using CPU")
    return torch.device("cpu")


def stratified_split(labels: Sequence[int], frac: float, seed: int) -> tuple[list[int], list[int]]:
    """Return (keep, held) indices with `frac` of each class held out (≥1 when the class has ≥3)."""
    rng = np.random.default_rng(seed)
    keep, held = [], []
    labels = np.asarray(labels)
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        rng.shuffle(idx)
        k = int(round(len(idx) * frac))
        if len(idx) >= 3:
            k = max(1, k)
        held += idx[:k].tolist()
        keep += idx[k:].tolist()
    return sorted(keep), sorted(held)


# ----------------------------------------------------------------------------- metrics
def root_metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict[str, Any]:
    pred = (p >= threshold).astype(int)
    if len(y) == 0:
        return {"support": 0}
    return {"precision": float(precision_score(y, pred, zero_division=0)) if pred.sum() else None,
            "recall": float(recall_score(y, pred, zero_division=0)) if y.sum() else None,
            "f1": float(f1_score(y, pred, zero_division=0)) if (y.sum() or pred.sum()) else None,
            "accuracy": float((y == pred).mean()),
            "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
            "support": int(len(y)), "positives": int(y.sum()), "negatives": int(len(y) - y.sum()),
            "threshold": float(threshold), "unit": "root"}


def tune_threshold(y: np.ndarray, p: np.ndarray, beta: float = 2.0, default: float = 0.5) -> float:
    """Threshold maximising F_beta on VALIDATION scores (beta = 2 favours recall)."""
    if len(y) == 0 or y.sum() == 0 or y.sum() == len(y):
        return default
    best_t, best = default, -1.0
    for t in np.round(np.arange(0.05, 0.96, 0.01), 2):
        pred = p >= t
        tp = float((pred & (y == 1)).sum()); fp = float((pred & (y == 0)).sum()); fn = float((~pred & (y == 1)).sum())
        denom = (1 + beta ** 2) * tp + beta ** 2 * fn + fp
        fb = (1 + beta ** 2) * tp / denom if denom else 0.0
        if fb > best + 1e-12:
            best, best_t = fb, float(t)
    return best_t


@torch.no_grad()
def score_roots(model: SPDGNN, graphs: list[dict[str, Any]], std: Standardizer, device: torch.device,
                batch_size: int = 64) -> np.ndarray:
    if not graphs:
        return np.zeros(0)
    model.eval()
    probs: list[float] = []
    for batch in DataLoader([to_pyg(g, std) for g in graphs], batch_size=batch_size):
        batch = batch.to(device)
        p = torch.softmax(model(batch.x, batch.edge_index), 1)[:, 1]
        probs += p[batch.ptr[:-1]].cpu().tolist()
    return np.asarray(probs)


@torch.no_grad()
def loss_on(model: SPDGNN, loader: DataLoader, device: torch.device, pos_weight: float, alpha: float) -> float:
    model.eval()
    tot, n = 0.0, 0
    for batch in loader:
        batch = batch.to(device)
        mask = batch.y >= 0
        if mask.any():
            tot += recall_focused_loss(model(batch.x, batch.edge_index)[mask], batch.y[mask], pos_weight, alpha).item() * int(mask.sum())
            n += int(mask.sum())
    return tot / max(n, 1)


# ----------------------------------------------------------------------------- one fold
def train_one(train: list[dict], val: list[dict], cfg: dict[str, Any], device: torch.device, seed: int,
              title: str = "SPD-GNN Training", stream=None) -> dict[str, Any]:
    import sys

    stream = stream or sys.stderr
    tcfg, mcfg = cfg["train"], cfg["model"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    std = Standardizer().fit(train)
    y_tr = np.array([int(g["root_label"]) for g in train])
    n_pos, n_neg = int(y_tr.sum()), int(len(y_tr) - y_tr.sum())
    raw_w = (n_neg / n_pos) if n_pos else float("nan")
    pos_weight = max(raw_w if n_pos else 1.0, float(tcfg.get("min_pos_weight", 1.0)))
    alpha = float(tcfg["recall_alpha"])
    bs = int(tcfg.get("batch_size", 32))
    gen = torch.Generator().manual_seed(seed)
    tl = DataLoader([to_pyg(g, std) for g in train], batch_size=bs, shuffle=True, generator=gen)
    vl = DataLoader([to_pyg(g, std) for g in val], batch_size=bs)
    model = SPDGNN(**{k: mcfg[k] for k in ("in_dim", "hidden_dim", "heads", "out_dim", "dropout", "bn_momentum")}).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(tcfg["lr"]), weight_decay=float(tcfg["weight_decay"]))
    sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=int(tcfg["t0"]), T_mult=int(tcfg["t_mult"]))
    epochs, patience = int(tcfg["epochs"]), int(tcfg.get("early_stopping_patience", 25))
    eta = EpochETA(epochs)
    best = {"val_loss": math.inf, "epoch": -1, "state": None, "opt": None}
    history = []
    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    stopped_early = False
    for epoch in range(1, epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        tot, cnt = 0.0, 0
        for batch in tl:
            batch = batch.to(device)
            mask = batch.y >= 0
            if not mask.any() or batch.num_nodes < 2:   # BatchNorm needs >= 2 nodes
                continue
            opt.zero_grad()
            loss = recall_focused_loss(model(batch.x, batch.edge_index)[mask], batch.y[mask], pos_weight, alpha)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), float(tcfg["grad_clip"]))
            opt.step()
            tot += loss.item() * int(mask.sum())
            cnt += int(mask.sum())
        sched.step(epoch)
        train_time = time.perf_counter() - t_ep
        tv = time.perf_counter()
        vloss = loss_on(model, vl, device, pos_weight, alpha) if val else tot / max(cnt, 1)
        val_time = time.perf_counter() - tv
        eta.record(time.perf_counter() - t_ep)
        vram = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0.0
        if vloss < best["val_loss"] - 1e-6:
            best = {"val_loss": vloss, "epoch": epoch, "state": copy.deepcopy(model.state_dict()),
                    "opt": copy.deepcopy(opt.state_dict())}
        since = epoch - best["epoch"]
        history.append({"epoch": epoch, "train_loss": tot / max(cnt, 1), "val_loss": vloss,
                        "train_seconds": round(train_time, 3), "val_seconds": round(val_time, 3),
                        "vram_gb": round(vram, 3), "lr": opt.param_groups[0]["lr"]})
        stream.write(f"{title}\n  Epoch: {epoch} / {epochs}\n  Train Loss: {history[-1]['train_loss']:.4f}\n"
                     f"  Validation Loss: {vloss:.4f}\n  Training duration: {train_time:.2f} s   Validation duration: {val_time:.2f} s\n"
                     f"  GPU: {gpu}\n  VRAM Used: {vram:.2f} GB\n  Average Epoch Time: {eta.avg:.2f} seconds\n"
                     f"  Elapsed Time: {fmt_hms(eta.elapsed())}\n  Estimated Remaining Time: {fmt_hms(eta.remaining(epoch))}\n"
                     f"  Estimated Total Training Time: {fmt_hms(eta.total_estimate(epoch))}\n"
                     f"  Early stopping: best epoch {best['epoch']}, {since}/{patience} epochs without improvement\n")
        stream.flush()
        if since >= patience:
            stopped_early = True
            stream.write(f"  Early stopping triggered at epoch {epoch}\n")
            break
    model.load_state_dict(best["state"])
    p_val = score_roots(model, val, std, device)
    y_val = np.array([int(g["root_label"]) for g in val])
    thr = tune_threshold(y_val, p_val, float(tcfg.get("threshold_beta", 2.0)),
                         float(cfg.get("inference", {}).get("threshold", 0.5)))
    return {"model": model, "std": std, "threshold": thr, "history": history, "best_epoch": best["epoch"],
            "optimizer_state": best["opt"], "stopped_early": stopped_early, "pos_weight_raw": raw_w,
            "pos_weight": pos_weight, "train_pos": n_pos, "train_neg": n_neg, "gpu": gpu,
            "training_seconds": round(eta.elapsed(), 2), "val_metrics": root_metrics(y_val, p_val, thr)}


def save_checkpoint(path: Path, res: dict[str, Any], cfg: dict[str, Any], fold: dict[str, Any],
                    seed: int, dataset_hash: str, feature_names: Sequence[str]) -> None:
    import torch_geometric

    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": res["model"].state_dict(), "optimizer_state": res["optimizer_state"],
                "model_cfg": cfg["model"], "train_cfg": cfg["train"], "feature_schema": list(feature_names),
                "label_mapping": LABEL_MAPPING, "standardizer": res["std"].to_dict(), "threshold": res["threshold"],
                "pos_weight": res["pos_weight"], "pos_weight_raw": res["pos_weight_raw"], "best_epoch": res["best_epoch"],
                "seed": seed, "fold": fold, "dataset_sha256": dataset_hash,
                "versions": {"torch": torch.__version__, "torch_geometric": torch_geometric.__version__}}, path)


def load_model(ckpt_path: Path, device: torch.device | None = None) -> tuple[SPDGNN, dict[str, Any]]:
    device = device or select_device()
    blob = torch.load(ckpt_path, map_location=device, weights_only=False)
    mcfg = blob["model_cfg"]
    model = SPDGNN(**{k: mcfg[k] for k in ("in_dim", "hidden_dim", "heads", "out_dim", "dropout", "bn_momentum")}).to(device)
    model.load_state_dict(blob["state_dict"])
    model.eval()
    blob["std_obj"] = Standardizer.from_dict(blob["standardizer"])
    return model, blob


# ----------------------------------------------------------------------------- LOCO
def dataset_hash(graphs: list[dict[str, Any]]) -> str:
    h = hashlib.sha256()
    for g in sorted(graphs, key=graph_id):
        h.update(graph_id(g).encode())
        h.update(np.ascontiguousarray(g["x"]).tobytes())
        h.update(np.ascontiguousarray(g["edge_index"]).tobytes())
        h.update(str(int(g["root_label"])).encode())
    return h.hexdigest()


def leakage_audit(graphs: list[dict[str, Any]]) -> dict[str, Any]:
    """Cross-case overlap of SP root addresses and of SP-Graph node addresses."""
    cases = sorted({g["case"] for g in graphs})
    roots = {c: {g["root"] for g in graphs if g["case"] == c and int(g["root_label"]) == 1} for c in cases}
    nodes = {c: set().union(*[set(g["nodes"]) for g in graphs if g["case"] == c]) if any(g["case"] == c for g in graphs) else set()
             for c in cases}
    root_overlap = {a: {b: len(roots[a] & roots[b]) for b in cases} for a in cases}
    node_overlap = {a: {b: len(nodes[a] & nodes[b]) for b in cases} for a in cases}
    shared_roots = {}
    for c in cases:
        others = set().union(*[roots[o] for o in cases if o != c]) if len(cases) > 1 else set()
        shared_roots[c] = {"sp_roots": len(roots[c]), "also_root_in_other_cases": len(roots[c] & others)}
    return {"sp_root_overlap_matrix": root_overlap, "graph_node_overlap_matrix": node_overlap,
            "sp_roots_shared_with_other_cases": shared_roots}


def run_loco(graphs: list[dict[str, Any]], cfg: dict[str, Any], ckpt_dir: Path, stream=None,
             feature_names: Sequence[str] = ()) -> dict[str, Any]:
    """Leave-one-case-out cross-validation. Returns manifest, per-fold and pooled results."""
    tcfg = cfg["train"]
    seed = int(tcfg.get("seed", 42))
    device = select_device(cfg.get("inference", {}).get("device", "auto"))
    labelled = [g for g in graphs if int(g["root_label"]) in (0, 1)]
    cases = sorted({g["case"] for g in labelled})
    dhash = dataset_hash(labelled)
    manifest = {"protocol": "leave-one-case-out", "seed": seed, "dataset_sha256": dhash,
                "unit": "root (one SP-Graph per (case, root))", "folds": []}
    folds, pooled_y, pooled_p, pooled_pred = [], [], [], []
    predictions = []
    for k, held in enumerate(cases):
        side = [g for g in labelled if g["case"] != held]
        test = [g for g in labelled if g["case"] == held]
        y_side = [int(g["root_label"]) for g in side]
        if len(set(y_side)) < 2:
            folds.append({"held_out_case": held, "status": "skipped: training side lacks one class"})
            continue
        keep, held_idx = stratified_split(y_side, float(tcfg.get("val_fraction", 0.15)), seed + k)
        train, val = [side[i] for i in keep], [side[i] for i in held_idx]
        res = train_one(train, val, cfg, device, seed + k, title=f"SPD-GNN Training (fold {k + 1}/{len(cases)}, held-out {held})",
                        stream=stream)
        t0 = time.perf_counter()
        p_test = score_roots(res["model"], test, res["std"], device)
        infer_s = time.perf_counter() - t0
        y_test = np.array([int(g["root_label"]) for g in test])
        train_roots = {g["root"] for g in train} | {g["root"] for g in val}
        disjoint = np.array([g["root"] not in train_roots for g in test], dtype=bool)
        fold = {"fold": k, "held_out_case": held, "train_cases": sorted({g["case"] for g in train}),
                "train_ids": sorted(graph_id(g) for g in train), "val_ids": sorted(graph_id(g) for g in val),
                "test_ids": sorted(graph_id(g) for g in test), "threshold": res["threshold"],
                "checkpoint": f"fold_{held}.pt"}
        manifest["folds"].append(fold)
        save_checkpoint(ckpt_dir / f"fold_{held}.pt", res, cfg, fold, seed + k, dhash, feature_names)
        m_test = root_metrics(y_test, p_test, res["threshold"])
        m_disj = root_metrics(y_test[disjoint], p_test[disjoint], res["threshold"])
        folds.append({"held_out_case": held, "status": "ok", "test": m_test, "test_address_disjoint": m_disj,
                      "validation": res["val_metrics"], "threshold": res["threshold"],
                      "pos_weight_raw": res["pos_weight_raw"], "pos_weight_used": res["pos_weight"],
                      "train_roots_pos": res["train_pos"], "train_roots_neg": res["train_neg"],
                      "val_roots": len(val), "test_roots": len(test), "test_graphs": len(test),
                      "best_epoch": res["best_epoch"], "stopped_early": res["stopped_early"],
                      "training_seconds": res["training_seconds"], "inference_seconds": round(infer_s, 4),
                      "device": str(device), "gpu": res["gpu"], "checkpoint": fold["checkpoint"],
                      "history": res["history"]})
        pooled_y += y_test.tolist()
        pooled_p += p_test.tolist()
        pooled_pred += (p_test >= res["threshold"]).astype(int).tolist()
        for g, p in zip(test, p_test):
            predictions.append({"case": g["case"], "root": g["root"], "label": int(g["root_label"]), "p_sp": float(p),
                                "pred": int(p >= res["threshold"]), "threshold": res["threshold"], "fold": k})
    y, pr = np.asarray(pooled_y), np.asarray(pooled_pred)
    pooled = root_metrics(y, pr.astype(float), 0.5) if len(y) else {"support": 0}
    if len(y):
        pooled["note"] = "pooled over held-out folds; each fold uses its own validation-tuned threshold"
        pooled.pop("threshold", None)
    ok = [f for f in folds if f.get("status") == "ok"]
    macro = {}
    for m in ("precision", "recall", "f1"):
        vals = [f["test"][m] for f in ok if f["test"].get(m) is not None]
        macro[m] = {"mean": float(np.mean(vals)) if vals else None, "n_folds": len(vals)}
    return {"manifest": manifest, "folds": folds, "pooled_test": pooled, "macro_test": macro,
            "predictions": predictions, "leakage": leakage_audit(labelled), "dataset_sha256": dhash,
            "label_mapping": LABEL_MAPPING}


@torch.no_grad()
def predict_with_checkpoint(ckpt: Path, graphs: list[dict[str, Any]], device: torch.device) -> tuple[dict[str, float], float]:
    model, blob = load_model(ckpt, device)
    p = score_roots(model, graphs, blob["std_obj"], device)
    return {g["root"]: float(v) for g, v in zip(graphs, p)}, float(blob["threshold"])
