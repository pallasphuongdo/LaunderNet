"""Build data/labels/sp_dataset.csv.gz using Formula 3.

Inputs (all optional except the ETTracker dataset):
  data/labels/sources/etherscan.csv   S1   columns: address, category[, name]
  data/labels/sources/xblock.csv      S2
  data/labels/sources/dune.csv        S3
  reference/ettracker/SP-Dataset.zip  pre-fused ETTracker SP-Dataset

Procedure:
  1. Formula 3 over S1..S3 for every address that appears in at least one source file.
  2. Addresses without any per-source record take the pre-fused ETTracker label
     (provenance `ettracker_sp_dataset`).
  3. Raw categories are mapped to SP categories; Unknown/Hacker stay non-SP.
No label is invented: an address absent from every input stays unlabeled.
XBlock and Dune are never queried; Etherscan name tags are PRO-only and are
therefore only used if the user supplies them as a file.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from ..utils.timing import write_json
from .formula3 import DEFAULT_PRIORITY, DEFAULT_SOURCES, fuse_sources
from .sp_dataset import load_ettracker_labels, map_category, save_sp_table


def read_source_file(path: Path) -> dict[str, tuple[str, str]]:
    if not path.exists():
        return {}
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if "address" not in df.columns or "category" not in df.columns:
        raise ValueError(f"{path}: needs columns address, category[, name]")
    names = df["name"] if "name" in df.columns else [""] * len(df)
    return {a.lower(): (c, n) for a, c, n in zip(df["address"], df["category"], names) if a}


def build_sp_dataset(labels_dir: Path, ettracker_path: Path | None) -> dict[str, Any]:
    sources_dir = labels_dir / "sources"
    per_source = {s: read_source_file(sources_dir / f"{s}.csv") for s in DEFAULT_SOURCES}
    fused = fuse_sources({s: {a: c for a, (c, _) in m.items()} for s, m in per_source.items()},
                         DEFAULT_SOURCES, DEFAULT_PRIORITY)
    rows = []
    for addr, (cat, src) in fused.items():
        name = per_source[src][addr][1]
        rows.append((addr, cat, name, f"formula3:{src}"))
    fused_df = pd.DataFrame(rows, columns=["address", "raw_category", "name", "provenance"])

    ett_stats: dict[str, Any] = {}
    if ettracker_path is not None and ettracker_path.exists():
        ett, ett_stats = load_ettracker_labels(ettracker_path)
        ett = ett[~ett["address"].isin(set(fused_df["address"]))]
        ett = ett.assign(provenance="ettracker_sp_dataset")[["address", "raw_category", "name", "provenance"]]
        df = pd.concat([fused_df, ett], ignore_index=True)
    else:
        df = fused_df
    if df.empty:
        raise FileNotFoundError("No label source found. Run `python -m laundernet.cli fetch-references` first.")
    df["category"] = df["raw_category"].map(map_category).fillna("")
    df = df[["address", "category", "raw_category", "name", "provenance"]]
    save_sp_table(df, labels_dir / "sp_dataset.csv.gz")
    is_sp = df["category"] != ""
    report = {
        "total_addresses": int(len(df)),
        "sp_addresses": int(is_sp.sum()),
        "non_sp_labels": int((~is_sp).sum()),
        "sp_category_counts": df.loc[is_sp, "category"].value_counts().to_dict(),
        "raw_category_counts": df["raw_category"].value_counts().to_dict(),
        "provenance_counts": df["provenance"].value_counts().to_dict(),
        "per_source_records": {s: len(m) for s, m in per_source.items()},
        "formula3_assignments": int(len(fused_df)),
        "ettracker_dataset": ett_stats,
        "limitations": [
            "The per-source (Etherscan/XBlock/Dune) records behind the published ETTracker SP-Dataset are not public; "
            "the original three-source fusion is NOT re-executed for those addresses.",
            "Etherscan name tags (nametag/getaddresstag) are PRO+ only; the free API cannot supply S1 labels.",
            "XBlock and Dune APIs are not queried by design.",
        ],
    }
    write_json(labels_dir / "sp_dataset_report.json", report)
    return report
