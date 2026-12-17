"""Address-set metrics with explicit evaluation universes (Bug 4).

Root cause of TP > truth_in_dataset (e.g. AscendEX 20 > 14): the old
`truth_in_dataset` was computed inside the MCR function from ETH transfers only
(EOA + internal), whereas predictions — and therefore TP — also contain
addresses reached through TOKEN transfers.  The two numbers referred to
different address universes.

Corrected bookkeeping: one universe U = every address of the case's normalized
transfers (all three types) plus the seeds.  For every method / stage:

  TP = |P ∩ G|,  FP = |P ∖ G|,  FN = |G ∖ P|
  FN_missing_data = |G ∖ U|              (the address never occurs in the input)
  FN_algorithm    = |(G ∩ U) ∖ P|        (available but not detected)
  recall_end_to_end = TP / |G|
  recall_available  = TP / |G ∩ U|
Invariant (asserted): P ⊆ U ⇒ TP ≤ |G ∩ U|.
"""
from __future__ import annotations

import re
from typing import Any, Iterable

_ADDR = re.compile(r"^0x[0-9a-f]{40}$")


def normalize_address(a: Any) -> str | None:
    """Lower-case, strip; None if not a 20-byte hex address."""
    if not isinstance(a, str):
        return None
    s = a.strip().lower()
    return s if _ADDR.match(s) else None


def normalize_set(addresses: Iterable[Any]) -> tuple[set[str], dict[str, int]]:
    out: set[str] = set()
    invalid = dup = 0
    for a in addresses:
        n = normalize_address(a)
        if n is None:
            invalid += 1
        elif n in out:
            dup += 1
        else:
            out.add(n)
    return out, {"invalid": invalid, "duplicates": dup}


def safe_div(a: float, b: float) -> float | None:
    return a / b if b else None


def prf(pred: Iterable[str], truth: Iterable[str]) -> dict[str, float | int | None]:
    """Precision = TP/(TP+FP), Recall = TP/(TP+FN), F1 = harmonic mean (None when undefined)."""
    p, t = set(pred), set(truth)
    tp, fp, fn = len(p & t), len(p - t), len(t - p)
    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    if precision is None or recall is None or precision + recall == 0:
        f1 = 0.0 if (precision is not None and recall is not None) else None
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1,
            "predicted": len(p), "truth": len(t)}


def universe_metrics(pred: Iterable[str], truth: Iterable[str], universe: set[str], stage: str = "") -> dict[str, Any]:
    p, _ = normalize_set(pred)
    g, _ = normalize_set(truth)
    outside_pred = p - universe
    if outside_pred:
        raise AssertionError(f"[{stage}] {len(outside_pred)} predicted addresses are not in the input universe, "
                             f"e.g. {sorted(outside_pred)[:3]}")
    g_in = g & universe
    m = prf(p, g)
    if m["tp"] > len(g_in):
        raise AssertionError(f"[{stage}] TP {m['tp']} > ground truth in input {len(g_in)}")
    precision = m["precision"]
    recall_av = safe_div(m["tp"], len(g_in))
    f1_av = (2 * precision * recall_av / (precision + recall_av)) if (precision and recall_av) else (
        0.0 if precision is not None and recall_av is not None else None)
    return {**m, "recall_end_to_end": m["recall"], "recall_available": recall_av, "f1_available": f1_av,
            "ground_truth_total": len(g), "ground_truth_in_input_graph": len(g_in),
            "ground_truth_outside_input_graph": len(g) - len(g_in),
            "fn_missing_data": len(g - universe), "fn_algorithm": len(g_in - p)}
