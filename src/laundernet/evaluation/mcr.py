"""Money Coverage Ratio (MCR) — corrected accounting (Bug 3).

Root cause of the old values (uncapped MCR ≈ 796): the old numerator summed ALL
ETH sent by every detected address.  Funds that cycle through DEX routers,
service providers or back-and-forth gang transfers were counted once per hop,
so the numerator was unbounded.  Capping at 1 only hid this.

Corrected quantities (one unit — ETH — and one scope — the case's normalized
EOA + internal ETH transfers, failed and self-transfers excluded — for every
method):

  A_raw          Σ ETH sent by the detected set (old numerator, reported only)
  A_unique       max flow from the seed(s) into the detected set (super-sink
                 over M ∖ seeds).  Flow conservation counts every wei at most
                 once, whatever cycles or repeated paths exist.
  A_seed         max flow from the seed(s) to every other address = all ETH
                 that left the seed inside the dataset (upper bound of A_unique)
  A_stolen       independently documented stolen amount in ETH
                 (configs/cases.yaml: stolen_amount_eth + stolen_amount_source);
                 None when not supplied.

  MCR            = min(A_unique, A_seed, A_stolen) / A_stolen     ∈ [0, 1]
                   (None = "unavailable" when A_stolen is missing)
  MCR_seed_scope = A_unique / A_seed                               ∈ [0, 1]
                   (coverage of the ETH that left the seed in the dataset;
                    a different, explicitly named denominator)
Token-denominated heists: A_unique only counts ETH, so an ETH-equivalent
A_stolen would not share the flow scope; leave stolen_amount_eth empty unless
the stolen asset was ETH.
"""
from __future__ import annotations

from typing import Any, Iterable

import pandas as pd

from ..detection.max_flow import FlowTracer, joint_max_flow


def eth_transfers(transfers: pd.DataFrame) -> pd.DataFrame:
    t = transfers[transfers["tx_type"].isin(["EOA", "INTERNAL"])]
    t = t[(t["is_error"].astype(int) == 0) & (t["value"].astype(float) > 0) & (t["from"] != t["to"])]
    return t.drop_duplicates("record_id")


class MoneyCoverage:
    """Builds the ETH flow network of a case once and evaluates any detected set."""

    def __init__(self, transfers: pd.DataFrame, seeds: list[str], stolen_eth: float | None = None,
                 unit: float = 1e-9):
        self.t = eth_transfers(transfers)
        self.seeds = [s.lower() for s in seeds]
        self.stolen = float(stolen_eth) if stolen_eth not in (None, "") else None
        self.tracer = FlowTracer(self.t, self.seeds, unit=unit) if len(self.t) else None
        everyone = set(self.t["from"]) | set(self.t["to"])
        self.A_seed = joint_max_flow(self.tracer, everyone - set(self.seeds)) if self.tracer else 0.0

    def evaluate(self, pred: Iterable[str]) -> dict[str, Any]:
        p = {a.lower() for a in pred}
        a_raw = float(self.t.loc[self.t["from"].isin(p), "value"].sum())
        targets = p - set(self.seeds)
        a_unique = joint_max_flow(self.tracer, targets) if (self.tracer and targets) else 0.0
        out = {"A_raw_eth": a_raw, "A_unique_eth": a_unique, "A_seed_eth": self.A_seed,
               "A_stolen_eth": self.stolen,
               "mcr_seed_scope": (a_unique / self.A_seed) if self.A_seed > 0 else None}
        if self.stolen and self.stolen > 0:
            out["mcr"] = min(a_unique, self.A_seed, self.stolen) / self.stolen
        else:
            out["mcr"] = None
        for k in ("mcr", "mcr_seed_scope"):
            v = out[k]
            if v is not None and not (-1e-12 <= v <= 1 + 1e-9):
                raise AssertionError(f"{k}={v} outside [0,1] — accounting error")
        return out


def money_coverage_ratio(transfers: pd.DataFrame, pred: Iterable[str], truth: Iterable[str],
                         variant: str = "code") -> dict[str, Any]:
    """LEGACY definitions (DenseFlow_Tool code / DenseFlow+ printed formula), kept only so the
    original experiment can be reproduced and compared.  Not used for corrected reporting."""
    t = eth_transfers(transfers)
    p, g = set(pred), set(truth)
    num = float(t.loc[t["from"].isin(p), "value"].sum())
    den = float(t.loc[t["from"].isin(g), "value"].sum()) if variant == "code" else float(t.loc[t["to"].isin(g), "value"].sum())
    ratio = num / den if den > 0 else None
    return {"variant": variant, "numerator_eth": num, "denominator_eth": den, "uncapped": ratio,
            "mcr": None if ratio is None else min(1.0, ratio)}
