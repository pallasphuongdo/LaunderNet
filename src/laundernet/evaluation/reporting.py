"""Aggregated reports (CSV + JSON) and research figures.

Figures sample LARGE graphs for drawing only (`max_draw_nodes`); the detection
pipeline itself never drops data.  Colours follow one fixed categorical order
so a method or node role keeps its colour in every figure.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ..utils.timing import read_json, write_json  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
METHOD_COLORS = {"LaunderNet": SERIES[0], "ETTracker": SERIES[1], "DenseFlow": SERIES[2], "DenseFlow+": SERIES[6],
                 "GraphX": SERIES[5], "UMDG": SERIES[3], "LaunderNet - SPD-GNN": SERIES[4]}
METHOD_ORDER = ["ETTracker", "UMDG", "GraphX", "LaunderNet - SPD-GNN", "LaunderNet", "DenseFlow", "DenseFlow+"]
ROLE_COLORS = {"original_ml": SERIES[7], "intermediate_ml": SERIES[1], "leaf_ml": SERIES[3], "known_sp": SERIES[0],
               "predicted_sp": SERIES[6], "heuristic_sp": SERIES[4], "high_activity": "#999999", "other": "#cccccc"}
EDGE_TYPE_COLORS = {"EOA": SERIES[0], "INTERNAL": SERIES[1], "TOKEN": SERIES[2]}
TEXT = "#191919"
plt.rcParams.update({"axes.edgecolor": "#999999", "axes.labelcolor": TEXT, "xtick.color": "#666666",
                     "ytick.color": "#666666", "axes.grid": True, "grid.color": "#eeeeee", "grid.linewidth": 0.8,
                     "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
                     "font.size": 9, "figure.dpi": 130})


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def sample_for_drawing(g: nx.MultiDiGraph, keep: set[str], max_nodes: int = 300) -> nx.MultiDiGraph:
    """Visualization-only sample: always keep `keep`, then highest-degree nodes."""
    if g.number_of_nodes() <= max_nodes:
        return g
    chosen = set(list(keep)[:max_nodes])
    for a, _ in sorted(g.degree(), key=lambda x: -x[1]):
        if len(chosen) >= max_nodes:
            break
        chosen.add(a)
    return g.subgraph(chosen)


def draw_flow_graph(g: nx.MultiDiGraph, path: Path, title: str, color_by: str = "role",
                    highlight: set[str] | None = None, max_nodes: int = 300) -> None:
    seeds = {a for a, d in g.nodes(data=True) if d.get("role") == "original_ml"}
    h = sample_for_drawing(g, seeds | (highlight or set()), max_nodes)
    fig, ax = plt.subplots(figsize=(8, 6.5))
    if h.number_of_nodes() == 0:
        ax.text(0.5, 0.5, "empty graph", ha="center")
        _save(fig, path)
        return
    pos = nx.spring_layout(nx.Graph(h), seed=7, k=1.2 / np.sqrt(max(h.number_of_nodes(), 1)))
    if color_by == "edge_type":
        for t, c in EDGE_TYPE_COLORS.items():
            es = [(u, v) for u, v, d in h.edges(data=True) if d.get("tx_type") == t]
            nx.draw_networkx_edges(h, pos, edgelist=es, edge_color=c, width=0.8, alpha=0.7, arrowsize=6, ax=ax, label=t)
    else:
        nx.draw_networkx_edges(h, pos, edge_color="#bbbbbb", width=0.6, arrowsize=5, ax=ax)
    for role, c in ROLE_COLORS.items():
        ns = [a for a, d in h.nodes(data=True) if d.get("role", "other") == role]
        if ns:
            nx.draw_networkx_nodes(h, pos, nodelist=ns, node_color=c, node_size=28 if role != "original_ml" else 90,
                                   edgecolors="white", linewidths=0.8, ax=ax, label=role)
    if highlight:
        hs = [a for a in h.nodes() if a in highlight]
        nx.draw_networkx_nodes(h, pos, nodelist=hs, node_color="none", edgecolors=TEXT, linewidths=1.2,
                               node_size=60, ax=ax, label="highlighted")
    note = "" if h is g else f"  (drawing sample: {h.number_of_nodes()} of {g.number_of_nodes()} nodes)"
    ax.set_title(title + note, color=TEXT)
    ax.legend(loc="upper left", fontsize=7, frameon=False, bbox_to_anchor=(1.0, 1.0))
    ax.set_axis_off()
    _save(fig, path)


def draw_paths(paths: list[dict[str, Any]], path: Path, title: str, max_paths: int = 40) -> None:
    g = nx.DiGraph()
    for p in paths[:max_paths]:
        for hop in p["hops"]:
            if g.has_edge(hop["from"], hop["to"]):
                g[hop["from"]][hop["to"]]["flow"] += hop["flow_eth"]
            else:
                g.add_edge(hop["from"], hop["to"], flow=hop["flow_eth"])
    fig, ax = plt.subplots(figsize=(8, 6))
    if g.number_of_nodes() == 0:
        ax.text(0.5, 0.5, "no positive-flow paths", ha="center")
        ax.set_axis_off()
        _save(fig, path)
        return
    pos = nx.spring_layout(g, seed=3)
    w = np.array([d["flow"] for _, _, d in g.edges(data=True)])
    widths = 0.8 + 3.2 * (w / w.max() if w.max() > 0 else w)
    nx.draw_networkx_edges(g, pos, width=widths, edge_color=SERIES[0], arrowsize=8, ax=ax)
    nx.draw_networkx_nodes(g, pos, node_size=30, node_color=SERIES[1], edgecolors="white", ax=ax)
    ax.set_title(f"{title}  (edge width = max-flow ETH, {min(len(paths), max_paths)} paths)", color=TEXT)
    ax.set_axis_off()
    _save(fig, path)


def hist_by_group(values: pd.Series, groups: pd.Series, path: Path, title: str, xlabel: str) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    v = values.astype(float)
    bins = np.linspace(v.min(), v.max(), 30) if len(v) and v.max() > v.min() else 10
    for lab, c, name in ((True, SERIES[7], "Heist (GraphX ML)"), (False, SERIES[0], "Normal")):
        sub = v[groups == lab]
        if len(sub):
            ax.hist(sub, bins=bins, color=c, alpha=0.65, label=f"{name} (n={len(sub)})", edgecolor="white", linewidth=0.5)
    ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("addresses (log)")
    ax.set_title(title, color=TEXT)
    ax.legend(frameon=False, fontsize=8)
    _save(fig, path)


def training_curves(history: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ax.plot(history["epoch"], history["train_loss"], color=SERIES[0], lw=2, label="train")
    ax.plot(history["epoch"], history["val_loss"], color=SERIES[1], lw=2, label="validation")
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss (Eq. 4 + 5)")
    ax.set_title("SPD-GNN training", color=TEXT)
    ax.legend(frameon=False)
    _save(fig, path)


def confusion(cm: list[list[int]], path: Path, title: str) -> None:
    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    ax.imshow(cm, cmap="Blues")
    ax.grid(False)
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, str(v), ha="center", va="center", color="white" if v > cm.max() / 2 else TEXT)
    ax.set_xticks([0, 1], ["non-SP", "SP"])
    ax.set_yticks([0, 1], ["non-SP", "SP"])
    ax.set_xlabel("predicted")
    ax.set_ylabel("actual")
    ax.set_title(title, color=TEXT)
    _save(fig, path)


def sp_distribution(counts: dict[str, dict[str, int]], path: Path) -> None:
    cats = ["CEX", "DEX", "CrossChain", "Token", "Mixer", "NFT", "Others"]
    cases = list(counts)
    fig, ax = plt.subplots(figsize=(8, 3.8))
    x = np.arange(len(cases))
    bottom = np.zeros(len(cases))
    for i, c in enumerate(cats):
        vals = np.array([counts[k].get(c, 0) for k in cases], dtype=float)
        ax.bar(x, vals, bottom=bottom, color=SERIES[i], label=c, edgecolor="white", linewidth=1)
        bottom += vals
    ax.set_xticks(x, cases, rotation=30, ha="right")
    ax.set_ylabel("labeled SP addresses in EMDG")
    ax.set_title("Service Provider distribution", color=TEXT)
    ax.legend(frameon=False, ncol=1, fontsize=7, bbox_to_anchor=(1.0, 1.0), loc="upper left")
    _save(fig, path)


def performance_comparison(df: pd.DataFrame, path: Path, metric: str) -> None:
    methods = [m for m in METHOD_ORDER if m in set(df["method"])]
    cases = list(dict.fromkeys(df["case"]))
    fig, ax = plt.subplots(figsize=(9, 3.8))
    width = 0.8 / max(len(methods), 1)
    x = np.arange(len(cases))
    for i, m in enumerate(methods):
        vals = [df[(df.case == c) & (df.method == m)][metric].astype(float).fillna(0).sum() for c in cases]
        ax.bar(x + i * width - 0.4 + width / 2, vals, width * 0.92, color=METHOD_COLORS[m], label=m)
    ax.set_xticks(x, cases, rotation=30, ha="right")
    ax.set_ylabel(metric)
    if metric in ("precision", "recall", "recall_end_to_end", "f1", "mcr", "mcr_seed_scope"):
        ax.set_ylim(0, 1.05)
    ax.set_title(f"{metric} across the {len(cases)} cases", color=TEXT)
    ax.legend(frameon=False, fontsize=7, ncol=4)
    _save(fig, path)


def trajectory(df: pd.DataFrame, path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    ax.plot(df["step"], df["g"], color=SERIES[0], lw=2)
    if len(df):
        b = int(df["g"].idxmax())
        ax.scatter([df["step"][b]], [df["g"][b]], color=SERIES[1], s=36, zorder=3, label="best g(S)")
        ax.legend(frameon=False, fontsize=8)
    ax.set_xlabel("peeling step (nodes removed)")
    ax.set_ylabel("g(S)")
    ax.set_title(title, color=TEXT)
    _save(fig, path)


def size_classes(transfer_counts: dict[str, int]) -> dict[str, str]:
    """large if the case's normalized transfer count >= median over the cases."""
    if not transfer_counts:
        return {}
    med = float(np.median(list(transfer_counts.values())))
    return {c: ("large" if n >= med else "small") for c, n in transfer_counts.items()}


def aggregate(results_root: Path, processed_root: Path, cases: list[str]) -> dict[str, Any]:
    frames, abl = [], []
    for c in cases:
        p = results_root / "evaluation" / c / "evaluation.csv"
        if p.exists():
            frames.append(pd.read_csv(p))
        a = results_root / "evaluation" / c / "ablation.csv"
        if a.exists():
            abl.append(pd.read_csv(a))
    if not frames:
        raise FileNotFoundError("no per-case evaluation found — run `compare` first")
    df = pd.concat(frames, ignore_index=True)
    counts = {}
    for c in cases:
        rep = read_json(processed_root / c / "normalize_report.json", {}) or {}
        counts[c] = int(rep.get("transfers", 0))
    classes = size_classes(counts)
    df["size_class"] = df["case"].map(classes)
    out = results_root / "evaluation"
    df.to_csv(out / "all_cases_evaluation.csv", index=False)
    num = ["precision", "recall", "f1", "mcr", "expansion_rate_vs_ETTracker", "ml_addresses", "ml_transactions"]
    overall = df.groupby("method")[num].mean(numeric_only=True).reset_index()
    by_size = df.groupby(["size_class", "method"])[num].mean(numeric_only=True).reset_index()
    overall.to_csv(out / "summary_by_method.csv", index=False)
    by_size.to_csv(out / "summary_by_size_class.csv", index=False)
    if abl:
        pd.concat(abl, ignore_index=True).to_csv(out / "all_cases_ablation.csv", index=False)
    summary = {"cases": cases, "size_classes": classes, "transfer_counts": counts,
               "size_rule": f"large if normalized transfers >= median of the {len(cases)} cases",
               "mean_by_method": overall.to_dict("records"), "mean_by_size_class": by_size.to_dict("records"),
               "ground_truth_sources": sorted(set(df["ground_truth_source"]))}
    write_json(out / "all_cases_summary.json", summary)
    return {"df": df, "summary": summary}
