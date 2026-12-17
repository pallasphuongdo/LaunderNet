"""Service Provider Dataset (SP-Dataset).

Loads the published ETTracker SP-Dataset (already fused with Formula 3 by its
authors), maps its 15 raw categories onto the thesis / ETTracker Table 1
categories, and stores a compact table used by every tracker.

Raw category       -> SP category   (non-SP raw categories: Unknown, Hacker)
  CEX                 CEX
  DEX                 DEX
  CrossChain          CrossChain
  Token, StableCoin   Token
  Mixer               Mixer
  NFT                 NFT
  DeFi, Wallet, dApp,
  Tool, Stake, Sevice Others
"""
from __future__ import annotations

import gzip
import json
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from ..graph.graph_utils import SPLabels

CATEGORY_MAP: dict[str, str] = {
    "CEX": "CEX", "DEX": "DEX", "CrossChain": "CrossChain", "Token": "Token", "StableCoin": "Token",
    "Mixer": "Mixer", "NFT": "NFT", "DeFi": "Others", "Wallet": "Others", "dApp": "Others",
    "Tool": "Others", "Stake": "Others", "Sevice": "Others", "Service": "Others", "Others": "Others",
}
NON_SP_CATEGORIES = {"Unknown", "Hacker"}
SP_CATEGORIES = ("CEX", "DEX", "CrossChain", "Token", "Mixer", "NFT", "Others")


def map_category(raw: str) -> str | None:
    """Raw SP-Dataset category -> SP category, or None for non-SP labels."""
    if raw in NON_SP_CATEGORIES:
        return None
    return CATEGORY_MAP.get(raw)


def iter_ettracker_json(path: Path) -> Iterable[tuple[str, str, str]]:
    """Yield (address, raw_category, name) from SP-Dataset.json or SP-Dataset.zip."""
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as zf:
            name = next(n for n in zf.namelist() if n.endswith(".json"))
            with zf.open(name) as fh:
                data = json.load(fh)
    else:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    for raw_cat, entries in data.items():
        for entry in entries:
            for addr, name in entry.items():
                yield addr.lower(), raw_cat, str(name)


def load_ettracker_labels(path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    rows = []
    raw_counts: Counter = Counter()
    conflicts = 0
    seen: dict[str, str] = {}
    for addr, raw_cat, name in iter_ettracker_json(path):
        raw_counts[raw_cat] += 1
        if addr in seen and seen[addr] != raw_cat:
            conflicts += 1
        seen[addr] = raw_cat
        rows.append((addr, raw_cat, name))
    df = pd.DataFrame(rows, columns=["address", "raw_category", "name"]).drop_duplicates("address", keep="last")
    df["category"] = df["raw_category"].map(map_category)
    stats = {"raw_entries": int(sum(raw_counts.values())), "raw_category_counts": dict(raw_counts),
             "unique_addresses": int(len(df)), "addresses_with_conflicting_raw_categories": conflicts}
    return df, stats


def save_sp_table(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, compression="gzip")


def load_sp_table(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, compression="gzip", dtype=str, keep_default_na=False)


def sp_labels_from_table(df: pd.DataFrame, terminal: Iterable[str] = ("Mixer", "CrossChain", "CEX")) -> SPLabels:
    sp = df[df["category"].astype(str).isin(SP_CATEGORIES)]
    return SPLabels(dict(zip(sp["address"], sp["category"])), dict(zip(sp["address"], sp["name"])), terminal)


def load_sp_labels(labels_dir: Path, terminal: Iterable[str] = ("Mixer", "CrossChain", "CEX")) -> SPLabels | None:
    path = labels_dir / "sp_dataset.csv.gz"
    if not path.exists():
        return None
    return sp_labels_from_table(load_sp_table(path), terminal)
