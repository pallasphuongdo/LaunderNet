"""Laundering-stage coverage (placement / layering / integration).

Why this exists
---------------
MCR (mcr.py) measures how much of the seed's ETH a detected set accounts for.
It says nothing about *which laundering stages* that set reaches.  This module
answers the second question with the same rules for every method, so that
LaunderNet, ETTracker, DenseFlow and DenseFlow+ are judged identically.

Step 1 - stage of every address (method-independent)
----------------------------------------------------
On the case's shared normalized transfers (all types, successful, value > 0,
no self-transfers) we compute the hop distance h(a) of every address from the
seed(s) by breadth-first search over outgoing transfers.  An address then gets
one stage:

  h = 1                         -> placement   (first counterparties of the stolen
                                                 funds: swaps, first deposits,
                                                 first-hop accounts)
  h >= 2 and SP category in
      integration_categories    -> integration (cash-out / exit to another chain)
      layering_categories       -> layering    (mixers, DEX swaps, token/DeFi hops)
      other_categories          -> other
  h >= 2, not an SP:
      sends onward in the data  -> layering    (relay account)
      fully crawled, no outflow -> integration (final wallet / money mule)
      otherwise                 -> unknown     (history not in the data)
  not reachable from the seed   -> unreached   (never counted)

The category lists live in configs/stages.yaml so they can be aligned with the
thesis's Table 1 without touching code.

Step 2 - stage evidence of a method
-----------------------------------
For a detected set M the evidence set is

  E(M) = (M minus seeds)  plus  every SP that receives a qualifying transfer
                                from a non-SP address in (M minus seeds).

Seeds are excluded so that no method gets placement "for free" from the seed's
own transfers.  The same rule applied to Reference A (restricted to the data)
gives the reference stage profile of the case.

Step 3 - metrics (per case and method)
--------------------------------------
  n_<stage>                 |E(M) in stage|
  covered_<stage>           n_<stage> > 0
  stages_covered            number of the three stages covered (0-3)
  all_stages_covered        stages_covered == 3
  ref_present_<stage>       stage present in the Reference-A profile
  stage_recall_<stage>      |E(M)_s  and  E(Ref)_s| / |E(Ref)_s|   (None if E(Ref)_s empty)
  coverage_vs_reference     covered stages among those present in the reference
                            / stages present in the reference
  stage_mcr_<stage>         ETH max flow from the seed into E(M)_s
                            / ETH max flow from the seed into all stage-s addresses
                            (money coverage per stage; ETH only, like MCR)
"""
from __future__ import annotations

from collections import deque
from typing import Any, Iterable

import pandas as pd

STAGES = ("placement", "layering", "integration")

DEFAULT_CONFIG: dict[str, Any] = {
    "placement_hop": 1,
    "layering_categories": ["Mixer", "DEX", "Token", "NFT"],
    "integration_categories": ["CEX", "CrossChain"],
    "other_categories": ["Others"],
    "relay_counts_as": "layering",
    "final_wallet_counts_as": "integration",
    "stage_money": True,
}


def qualifying_transfers(transfers: pd.DataFrame) -> pd.DataFrame:
    t = transfers[(transfers["is_error"].astype(int) == 0) & (transfers["value"].astype(float) > 0)
                  & (transfers["from"] != transfers["to"])]
    return t.drop_duplicates("record_id")


class StageCoverage:
    """Assigns a laundering stage to every address of a case and scores any detected set."""

    def __init__(self, transfers: pd.DataFrame, seeds: Iterable[str], sp_category: dict[str, str],
                 crawled: Iterable[str] = (), config: dict[str, Any] | None = None,
                 money: Any | None = None):
        self.cfg = {**DEFAULT_CONFIG, **(config or {})}
        self.t = qualifying_transfers(transfers)
        self.seeds = {s.lower() for s in seeds}
        self.cat = {k.lower(): v for k, v in sp_category.items()}
        self.crawled = {a.lower() for a in crawled}
        self.money = money                      # an mcr.MoneyCoverage, reused for stage_mcr
        self.out_edges: dict[str, set[str]] = {}
        for f, to in zip(self.t["from"], self.t["to"]):
            self.out_edges.setdefault(f, set()).add(to)
        self.hop = self._hops()
        self.stage = {a: self._stage_of(a) for a in self.hop if a not in self.seeds}
        self._all_by_stage = {s: {a for a, st in self.stage.items() if st == s} for s in STAGES}
        self._denominator = {}
        if self.money is not None and self.cfg.get("stage_money") and self.money.tracer is not None:
            from ..detection.max_flow import joint_max_flow
            self._jmf = joint_max_flow
            for s in STAGES:
                tg = self._all_by_stage[s]
                self._denominator[s] = joint_max_flow(self.money.tracer, tg) if tg else 0.0

    # ------------------------------------------------------------------ step 1
    def _hops(self) -> dict[str, int]:
        hop = {s: 0 for s in self.seeds}
        q = deque(self.seeds)
        while q:
            a = q.popleft()
            for b in self.out_edges.get(a, ()):
                if b not in hop:
                    hop[b] = hop[a] + 1
                    q.append(b)
        return hop

    def _stage_of(self, a: str) -> str:
        h = self.hop.get(a)
        if h is None:
            return "unreached"
        if h <= int(self.cfg["placement_hop"]):
            return "placement"
        c = self.cat.get(a)
        if c is not None:
            if c in self.cfg["integration_categories"]:
                return "integration"
            if c in self.cfg["layering_categories"]:
                return "layering"
            return "other"
        if self.out_edges.get(a):
            return self.cfg["relay_counts_as"]
        if a in self.crawled:
            return self.cfg["final_wallet_counts_as"]
        return "unknown"

    def stage_table(self) -> pd.DataFrame:
        """One row per reachable address: hop, SP category, stage (for inspection)."""
        return pd.DataFrame([{"address": a, "hop": self.hop[a], "sp_category": self.cat.get(a),
                              "stage": st} for a, st in self.stage.items()]).sort_values(["hop", "stage"])

    # ------------------------------------------------------------------ step 2
    def evidence(self, pred: Iterable[str]) -> set[str]:
        m = {a.lower() for a in pred} - self.seeds
        ev = set(m)
        for a in m - set(self.cat):          # only SPs used by detected NON-SP accounts; an SP that a
            ev |= {b for b in self.out_edges.get(a, ()) if b in self.cat}   # method flagged counts itself,
        return ev                            # but its own counterparties do not

    def by_stage(self, ev: set[str]) -> dict[str, set[str]]:
        out = {s: set() for s in (*STAGES, "other", "unknown", "unreached")}
        for a in ev:
            out[self.stage.get(a, "unreached")].add(a)
        return out

    # ------------------------------------------------------------------ step 3
    def evaluate(self, pred: Iterable[str], truth: Iterable[str]) -> dict[str, Any]:
        mine = self.by_stage(self.evidence(pred))
        ref = self.by_stage(self.evidence(set(truth)))
        row: dict[str, Any] = {}
        for s in (*STAGES, "other", "unknown"):
            row[f"n_{s}"] = len(mine[s])
        covered = [s for s in STAGES if mine[s]]
        present = [s for s in STAGES if ref[s]]
        row["stages_covered"] = len(covered)
        row["all_stages_covered"] = len(covered) == 3
        row["covered_stages"] = "+".join(covered) or "none"
        row["reference_stages"] = "+".join(present) or "none"
        row["coverage_vs_reference"] = (len(set(covered) & set(present)) / len(present)) if present else None
        for s in STAGES:
            row[f"covered_{s}"] = bool(mine[s])
            row[f"ref_present_{s}"] = bool(ref[s])
            row[f"stage_recall_{s}"] = (len(mine[s] & ref[s]) / len(ref[s])) if ref[s] else None
            den = self._denominator.get(s)
            if den:
                row[f"stage_mcr_{s}"] = (self._jmf(self.money.tracer, mine[s]) / den) if mine[s] else 0.0
            else:
                row[f"stage_mcr_{s}"] = None
        return row

    def case_profile(self) -> dict[str, int]:
        """How many addresses of each stage exist in the case data (what is observable at all)."""
        return {s: len(v) for s, v in self._all_by_stage.items()} | {
            "other": sum(1 for v in self.stage.values() if v == "other"),
            "unknown": sum(1 for v in self.stage.values() if v == "unknown")}


def summarize(all_rows: pd.DataFrame) -> pd.DataFrame:
    """Per-method summary over cases."""
    g = all_rows.groupby("method", sort=False)
    out = pd.DataFrame({
        "cases": g.size(),
        "cases_all_three_stages": g["all_stages_covered"].sum(),
        "mean_stages_covered": g["stages_covered"].mean(),
        "cases_placement": g["covered_placement"].sum(),
        "cases_layering": g["covered_layering"].sum(),
        "cases_integration": g["covered_integration"].sum(),
        "mean_coverage_vs_reference": g["coverage_vs_reference"].mean(),
        **{f"mean_stage_recall_{s}": g[f"stage_recall_{s}"].mean() for s in STAGES},
        **{f"mean_stage_mcr_{s}": g[f"stage_mcr_{s}"].mean() for s in STAGES},
    })
    return out.reset_index()
