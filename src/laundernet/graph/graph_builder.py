"""Loading the shared dataset, isTrackable, and fund-flow graph persistence."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import networkx as nx
import pandas as pd

from ..utils.config import Paths, load_yaml
from ..utils.timing import read_json, write_json
from .graph_utils import ActivityOracle, SPLabels, TransferIndex, TransferPolicy

EDGE_COLS = ["record_id", "tx_hash", "tx_type", "from", "to", "value", "value_raw", "asset", "token_symbol",
             "token_decimals", "timestamp", "block_number", "is_error", "group_id"]


# --------------------------------------------------------------------------- dataset
@dataclass
class CaseData:
    case: str
    transfers: pd.DataFrame
    meta: pd.DataFrame
    index: TransferIndex
    activity: ActivityOracle
    start_block: int
    seeds: list[str]
    crawled: set[str] = field(default_factory=set)        # addresses with a usable history
    saturated: set[str] = field(default_factory=set)

    def has_history(self, address: str) -> bool:
        return address in self.crawled


def load_case_data(paths: Paths, case_cfg: dict[str, Any]) -> CaseData:
    case = case_cfg["name"]
    pdir = paths.processed_case(case)
    tpath = pdir / "transfers.csv.gz"
    if not tpath.exists():
        raise FileNotFoundError(f"{tpath} missing — run `python -m laundernet.cli normalize --case {case}`")
    df = pd.read_csv(tpath, compression="gzip", dtype={"value_raw": str, "trace_id": str, "token_symbol": str},
                     keep_default_na=False)
    for c in ("block_number", "timestamp", "is_error", "token_decimals", "log_index"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(-1 if c in ("token_decimals", "log_index") else 0).astype(int)
    df["value"] = pd.to_numeric(df["value"], errors="coerce").fillna(0.0)
    meta_path = pdir / "address_meta.csv"
    if meta_path.exists():
        try:
            meta = pd.read_csv(meta_path)
        except pd.errors.EmptyDataError:
            meta = pd.DataFrame(columns=["address"])
    else:
        meta = pd.DataFrame(columns=["address"])
    report = read_json(paths.raw_case(case) / "crawl_report.json", {}) or {}
    start_block = int((report.get("block_range") or {}).get("start_block") or 0)
    crawled, saturated = set(), set()
    if len(meta) and "mode" in meta.columns:
        was_crawled = meta["mode"].notna() & (meta["mode"].astype(str) != "")
        sat = (meta["saturated"].astype(str).str.lower().isin(["true", "1"]) if "saturated" in meta.columns
               else pd.Series(False, index=meta.index))
        crawled = set(meta.loc[was_crawled & ~sat, "address"])
        saturated = set(meta.loc[was_crawled & sat, "address"])
    return CaseData(case, df, meta, TransferIndex.from_frame(df), ActivityOracle(meta), start_block,
                    list(case_cfg["seeds"]), crawled, saturated)


# --------------------------------------------------------------------------- trackability
class Trackability:
    """isTrackable(α') shared by UMDG and GraphX.

    Order of rules (ETTracker ESWA'26 §3.1, §4.2–4.3; thesis SP1):
      1. labeled SP                         -> not trackable (SP recipient)
      2. probe saturated or n > 2000        -> not trackable (high-activity, omitted)
      3. n < 300                            -> trackable (low-activity ML address)
      4. 300 <= n <= 2000 (SPD candidate):
           mode "spd": SPD-GNN P(SP) >= threshold -> SP (stop) else trackable
           mode "heuristic": n > 1000 -> unlabeled SP (stop) else trackable
           mode "none": trackable (ablation without SPD-GNN; labeled SPs still stop)
      5. history unknown (beyond crawl horizon) -> trackable (no data will be found)
    """

    def __init__(self, sp: SPLabels, activity: ActivityOracle, cfg: dict[str, Any], mode: str = "heuristic",
                 predictions: dict[str, float] | None = None, threshold: float = 0.5):
        t = cfg.get("trackability", {})
        self.sp = sp
        self.activity = activity
        self.low = int(t.get("low_activity_max", 300))
        self.high = int(t.get("spd_candidate_max", 2000))
        self.heur = int(t.get("heuristic_sp_min", 1000))
        self.mode = mode
        self.pred = predictions or {}
        self.threshold = threshold
        self.cache: dict[str, tuple[bool, str]] = {}

    def __call__(self, address: str) -> tuple[bool, str]:
        if address in self.cache:
            return self.cache[address]
        res = self._decide(address)
        self.cache[address] = res
        return res

    def _decide(self, a: str) -> tuple[bool, str]:
        if self.sp.is_sp(a):
            return False, f"labeled_sp:{self.sp.category(a)}"
        n, sat = self.activity.count(a)
        if n is None:
            return True, "unknown_activity"
        if sat or n > self.high:
            return False, "high_activity_omitted"
        if n < self.low:
            return True, "low_activity"
        if self.mode == "none":
            # ablation "LaunderNet − SPD-GNN": no detection of unlabeled SPs at all
            return True, "no_sp_detection"
        if self.mode == "spd":
            if a in self.pred:
                p = self.pred[a]
                return (False, "spd_sp") if p >= self.threshold else (True, "spd_non_sp")
            return (False, "heuristic_sp_no_prediction") if n > self.heur else (True, "heuristic_non_sp_no_prediction")
        return (False, "heuristic_sp") if n > self.heur else (True, "heuristic_non_sp")

    def is_spd_candidate(self, a: str) -> bool:
        if self.sp.is_sp(a):
            return False
        n, sat = self.activity.count(a)
        return n is not None and not sat and self.low <= n <= self.high


# --------------------------------------------------------------------------- persistence
def save_flow_graph(g: nx.MultiDiGraph, out_dir: Path, meta: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    nodes = pd.DataFrame([{"address": n, **d} for n, d in g.nodes(data=True)])
    edges = pd.DataFrame([{**d} for _, _, d in g.edges(data=True)], columns=EDGE_COLS)
    nodes.to_csv(out_dir / "nodes.csv", index=False)
    edges.to_csv(out_dir / "edges.csv.gz", index=False, compression="gzip")
    write_json(out_dir / "meta.json", meta)


def load_flow_graph(in_dir: Path) -> tuple[nx.MultiDiGraph, dict[str, Any]]:
    nodes = pd.read_csv(in_dir / "nodes.csv", keep_default_na=False)
    edges = pd.read_csv(in_dir / "edges.csv.gz", compression="gzip", dtype={"value_raw": str}, keep_default_na=False)
    g = nx.MultiDiGraph()
    for row in nodes.to_dict("records"):
        a = row.pop("address")
        g.add_node(a, **{k: v for k, v in row.items() if v != ""})
    for row in edges.to_dict("records"):
        row["value"] = float(row["value"] or 0.0)
        row["timestamp"] = int(row["timestamp"] or 0)
        row["block_number"] = int(row["block_number"] or 0)
        g.add_edge(row["from"], row["to"], key=row["record_id"], **row)
    return g, read_json(in_dir / "meta.json", {}) or {}


def policy_from_configs(root: Path | None = None) -> TransferPolicy:
    return TransferPolicy.from_config(load_yaml("graphx.yaml", root))
