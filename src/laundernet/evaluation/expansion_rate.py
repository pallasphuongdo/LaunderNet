"""Expansion Rate — discoveries beyond the baseline (RQ1, corrected definition).

  B = baseline detection set (normalized addresses, duplicates removed)
  O = method detection set
  additional = O ∖ B

Two separate references are used and never merged (Phase 4.1):
  Reference A — ETTracker published results (agreement / baseline comparison)
  Reference B — independently verified addresses
                (data/labels/<case>/verified_independent.csv with provenance)

  additional_in_reference_A   = |additional ∩ A|   (agreement with ETTracker; NOT independent)
  additional_verified         = |additional ∩ B|   (independent evidence only)
  expansion_rate_verified     = additional_verified / |B_baseline|   — None ("unavailable")
                                when Reference B does not exist for the case
  expansion_rate_unverified   = |additional| / |B_baseline|          (reported for context only)
"""
from __future__ import annotations

from typing import Any, Iterable


def expansion_rate(ours: Iterable[str], baseline: Iterable[str], reference_a: Iterable[str] = (),
                   reference_b: Iterable[str] | None = None) -> dict[str, Any]:
    o, b, a = set(ours), set(baseline), set(reference_a)
    add = o - b
    out = {
        "baseline_size": len(b), "ours_size": len(o), "additional": len(add),
        "expansion_rate_unverified": (len(add) / len(b)) if b else None,
        "coverage_rate": (len(o & b) / len(b)) if b else None,
        "additional_in_reference_A": len(add & a),
        "reference_B_available": reference_b is not None,
    }
    if reference_b is None:
        out.update({"additional_verified": None, "expansion_rate_verified": None})
    else:
        v = add & set(reference_b)
        out.update({"additional_verified": len(v), "expansion_rate_verified": (len(v) / len(b)) if b else None})
    return out
