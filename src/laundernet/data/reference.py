"""Reference material from the ETTracker repository (not blockchain data).

* fetch_references : download SP-Dataset.zip and the seven TrackResult graphs
                     from a pinned commit of github.com/fduwch/ETTracker
                     (the repository has no license, so files are not bundled)
* derive_seeds     : reproduce the seed addresses written in configs/cases.yaml
* build_ground_truth: pseudo-ground truth = ETTracker published ML addresses
"""
from __future__ import annotations

import shutil
import zipfile
from pathlib import Path
from typing import Any

import httpx
import networkx as nx
import pandas as pd

from ..utils.config import REQUIRED_CASES, Paths
from ..utils.logging import get_logger
from ..utils.timing import write_json

log = get_logger("reference")

ETTRACKER_REPO = "fduwch/ETTracker"
ETTRACKER_COMMIT = "aa8b56a116c2d6b42f6df01c590b3a25fcfc8ccf"
RAW_URL = "https://raw.githubusercontent.com/{repo}/{commit}/{path}"
# Cases whose TrackResult graph is published as {case}.zip containing {case}.gml.
ZIPPED_TRACKRESULTS = {"BybitExploiter"}


def fetch_references(paths: Paths, from_dir: Path | None = None, force: bool = False) -> dict[str, Any]:
    dest = Paths.ensure(paths.reference / "ettracker")
    files = ["SP-Dataset.zip"] + [
        f"TrackResult/{c}.zip" if c in ZIPPED_TRACKRESULTS else f"TrackResult/{c}.gml" for c in REQUIRED_CASES
    ]
    got = {}
    with httpx.Client(timeout=120, follow_redirects=True) as client:
        for rel in files:
            target = dest / rel
            if target.exists() and not force:
                got[rel] = "present"
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            if from_dir is not None:
                shutil.copyfile(from_dir / rel, target)
                got[rel] = "copied"
                continue
            url = RAW_URL.format(repo=ETTRACKER_REPO, commit=ETTRACKER_COMMIT, path=rel)
            log.info("downloading %s", url)
            with client.stream("GET", url) as resp:
                resp.raise_for_status()
                tmp = target.with_suffix(target.suffix + ".part")
                with open(tmp, "wb") as fh:
                    for chunk in resp.iter_bytes():
                        fh.write(chunk)
                tmp.replace(target)
                got[rel] = "downloaded"
    for c in sorted(ZIPPED_TRACKRESULTS & set(REQUIRED_CASES)):
        gml = dest / "TrackResult" / f"{c}.gml"
        if gml.exists() and not force:
            continue
        with zipfile.ZipFile(dest / "TrackResult" / f"{c}.zip") as zf:
            member = next(n for n in zf.namelist() if n.endswith(f"{c}.gml"))
            with zf.open(member) as src, open(gml, "wb") as out:
                shutil.copyfileobj(src, out)
        got[f"TrackResult/{c}.gml"] = "extracted"
    meta = {"repository": ETTRACKER_REPO, "commit": ETTRACKER_COMMIT, "files": got}
    write_json(dest / "provenance.json", meta)
    return meta


def trackresult_path(paths: Paths, case: str) -> Path:
    return paths.reference / "ettracker" / "TrackResult" / f"{case}.gml"


def load_trackresult(path: Path) -> nx.MultiDiGraph:
    g = nx.read_gml(path, label="id")
    mapping = {n: d["address"].lower() for n, d in g.nodes(data=True)}
    return nx.relabel_nodes(g, mapping)


def is_ml(d: dict[str, Any]) -> bool:
    return d.get("MLAddress") == 1 and d.get("SPAddress") != 1


def derive_seed(g: nx.MultiDiGraph) -> tuple[str, int]:
    """Sender of the chronologically first edge whose sender is ML and not SP."""
    edges = sorted(g.edges(data=True), key=lambda e: (e[2].get("timestamp", 0), e[2].get("hash", "")))
    for u, _, d in edges:
        if is_ml(g.nodes[u]):
            return u, int(d["timestamp"])
    raise ValueError("no ML sender found")


def build_ground_truth(paths: Paths, case: str) -> dict[str, Any]:
    """Write data/labels/{case}/ground_truth.csv from the ETTracker TrackResult.

    Columns: address, label (ml|sp), source.  `ml` rows are the pseudo-ground-truth
    laundering addresses (MLAddress=1 and SPAddress!=1).
    """
    g = load_trackresult(trackresult_path(paths, case))
    rows = []
    for a, d in g.nodes(data=True):
        if is_ml(d):
            rows.append((a, "ml"))
        elif d.get("SPAddress") == 1:
            rows.append((a, "sp"))
    df = pd.DataFrame(rows, columns=["address", "label"]).assign(source="ettracker_published_trackresult")
    out = Paths.ensure(paths.labels_case(case)) / "ground_truth.csv"
    user_file = paths.labels_case(case) / "ground_truth_user.csv"
    df.to_csv(out, index=False)
    stats = {"case": case, "ml_addresses": int((df.label == "ml").sum()), "sp_addresses": int((df.label == "sp").sum()),
             "reference_nodes": g.number_of_nodes(), "reference_edges": g.number_of_edges(),
             "source": "ettracker_published_trackresult", "user_override_present": user_file.exists()}
    write_json(paths.labels_case(case) / "ground_truth_meta.json", stats)
    return stats


def load_ground_truth(paths: Paths, case: str, source: str = "ettracker_published") -> tuple[set[str], str]:
    """Reference A (default: ETTracker published ML set) — normalized address set + provenance."""
    from ..evaluation.metrics import normalize_set

    user = paths.labels_case(case) / "ground_truth_user.csv"
    if source == "file" or user.exists():
        if not user.exists():
            raise FileNotFoundError(f"{user} not found (ground_truth.source=file)")
        df = pd.read_csv(user, dtype=str)
        col = df["label"] if "label" in df.columns else pd.Series(["ml"] * len(df))
        addrs, _ = normalize_set(a for a, l in zip(df["address"], col) if str(l).strip().lower() == "ml")
        return addrs, f"user_file:{user.name}"
    path = paths.labels_case(case) / "ground_truth.csv"
    if not path.exists():
        build_ground_truth(paths, case)
    df = pd.read_csv(path, dtype=str)
    addrs, _ = normalize_set(df.loc[df["label"] == "ml", "address"])
    return addrs, "ettracker_published_trackresult"


REFERENCE_B_COLUMNS = ("address", "source", "evidence", "verified_by")


def load_reference_b(paths: Paths, case: str) -> tuple[set[str] | None, dict[str, Any]]:
    """Reference B: independently verified laundering addresses.

    File: data/labels/<case>/verified_independent.csv with columns
    address, source, evidence, verified_by (all non-empty).  Rows without full
    provenance are rejected and counted.  Returns (None, info) when the file
    does not exist — expansion rates based on it are then "unavailable".
    LaunderNet never creates this file; it must come from independent evidence
    (e.g. incident reports, exchange freezes, court documents).
    """
    from ..evaluation.metrics import normalize_address

    path = paths.labels_case(case) / "verified_independent.csv"
    if not path.exists():
        return None, {"available": False, "path": str(path)}
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = [c for c in REFERENCE_B_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    ok, rejected = set(), 0
    sources = {}
    for row in df.to_dict("records"):
        a = normalize_address(row["address"])
        if a is None or not all(str(row[c]).strip() for c in REFERENCE_B_COLUMNS[1:]):
            rejected += 1
            continue
        ok.add(a)
        sources[a] = row["source"]
    return ok, {"available": True, "path": str(path), "addresses": len(ok), "rejected_rows": rejected,
                "sources": sorted(set(sources.values()))}


def ground_truth_audit(paths: Paths, case: str, universe: set[str] | None = None) -> dict[str, Any]:
    """Origin, size, normalization and coverage of Reference A and Reference B (kept separate)."""
    from ..evaluation.metrics import normalize_set

    audit: dict[str, Any] = {"case": case}
    a_path = paths.labels_case(case) / "ground_truth_user.csv"
    src_path = a_path if a_path.exists() else paths.labels_case(case) / "ground_truth.csv"
    raw = pd.read_csv(src_path, dtype=str) if src_path.exists() else pd.DataFrame(columns=["address", "label"])
    lab = raw["label"] if "label" in raw.columns else pd.Series(["ml"] * len(raw))
    ml_raw = [a for a, l in zip(raw.get("address", []), lab) if str(l).strip().lower() == "ml"]
    a_set, norm_stats = normalize_set(ml_raw)
    audit["reference_A"] = {"source": "user_file" if a_path.exists() else "ettracker_published_trackresult",
                            "file": str(src_path), "raw_rows": len(ml_raw), "addresses": len(a_set), **norm_stats}
    b_set, b_info = load_reference_b(paths, case)
    audit["reference_B"] = b_info
    if b_set is not None:
        audit["overlap_A_B"] = len(a_set & b_set)
        audit["B_not_in_A"] = len(b_set - a_set)
    if universe is not None:
        audit["reference_A_in_input_graph"] = len(a_set & universe)
        audit["reference_A_missing_from_input"] = len(a_set - universe)
        audit["reference_A_missing_examples"] = sorted(a_set - universe)[:10]
        if b_set is not None:
            audit["reference_B_in_input_graph"] = len(b_set & universe)
    return audit
