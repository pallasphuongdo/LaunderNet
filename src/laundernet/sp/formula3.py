"""Formula 3 — multi-source label assignment (ETTracker Eq. 3, thesis RP1 SP1).

                 ⎧ L1(a)                                if L1(a) = L2(a) = L3(a)
        L(a) =   ⎨
                 ⎩ L_{argmax_{i∈{1,2,3}} P(S_i)}(a)     otherwise

S1 = Etherscan, S2 = XBlock, S3 = Dune with priority P(S1) > P(S2) > P(S3).

Interpretation (docs/REFERENCE_ANALYSIS.md §6)
---------------------------------------------
"otherwise" selects the label of the highest-priority source.  The argmax is
taken over the sources that HAVE a label for `a` (availability-aware).  When S1
labels `a` this is identical to the literal reading; `strict=True` gives the
literal reading (only S1 can ever be selected; None if S1 has no label).
"""
from __future__ import annotations

from typing import Mapping, Sequence

DEFAULT_SOURCES: tuple[str, ...] = ("etherscan", "xblock", "dune")          # S1, S2, S3
DEFAULT_PRIORITY: dict[str, int] = {"etherscan": 3, "xblock": 2, "dune": 1}  # P(S1)>P(S2)>P(S3)


def formula3(labels: Sequence[str | None], priorities: Sequence[float] | None = None,
             strict: bool = False) -> tuple[str | None, int | None]:
    """Assign one label from the per-source labels [L1(a), L2(a), L3(a)].

    Returns (label, index_of_chosen_source).  index is None when no label exists.
    """
    n = len(labels)
    if n == 0:
        return None, None
    pr = list(priorities) if priorities is not None else [float(n - i) for i in range(n)]
    if len(pr) != n:
        raise ValueError("priorities must have one entry per source")
    if len(set(pr)) != n:
        raise ValueError("source priorities must be strictly ordered")
    # case 1: all sources agree (and actually provide a label)
    if all(l is not None for l in labels) and len(set(labels)) == 1:
        return labels[0], 0
    # case 2: argmax over source priority
    order = sorted(range(n), key=lambda i: pr[i], reverse=True)
    if strict:
        i = order[0]
        return labels[i], (i if labels[i] is not None else None)
    for i in order:
        if labels[i] is not None:
            return labels[i], i
    return None, None


def fuse_sources(source_labels: Mapping[str, Mapping[str, str]],
                 sources: Sequence[str] = DEFAULT_SOURCES,
                 priority: Mapping[str, float] = DEFAULT_PRIORITY,
                 strict: bool = False) -> dict[str, tuple[str, str]]:
    """Apply Formula 3 to every address seen in any source.

    Returns {address: (label, chosen_source_name)}.
    """
    addresses: set[str] = set()
    for s in sources:
        addresses |= set((source_labels.get(s) or {}).keys())
    pr = [priority[s] for s in sources]
    out: dict[str, tuple[str, str]] = {}
    for a in sorted(addresses):
        labs = [(source_labels.get(s) or {}).get(a) for s in sources]
        lab, idx = formula3(labs, pr, strict=strict)
        if lab is not None and idx is not None:
            out[a] = (lab, sources[idx])
    return out
