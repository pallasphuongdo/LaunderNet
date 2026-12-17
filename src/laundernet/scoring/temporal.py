"""Temporal suspicion (thesis RP1 SP2-ii, Eqs. 2–4; DenseFlow+ Eqs. 5–7).

* Account score (Gini-type concentration, Eq. 2):
      SCORE(i)_{T^k} = 2 Σ_{j=1..d} j·a_j / (d Σ_{j=1..d} a_j) − (d+1)/d
  over the d time segments of month T^k in TIME order (segment 1 = earliest).
  The thesis prints the denominator as dΣ j·a_j, which makes the score the
  constant (1−d)/d; DenseFlow+ Eq. 5 has dΣ a_j, which is implemented here
  (docs/REFERENCE_ANALYSIS.md D1).  Range: [−(d−1)/d, (d−1)/d]; positive when
  activity concentrates late in the month (Finding 3).

* TxSpike (DenseFlow+ Alg. 1, adapted from MultiBurst / HoloScope
  `recurFindAwakePt`): on the amount-weighted time histogram of an account,
  find the peak, its awakening point (max distance below the line from the
  series start to the peak), recurse on the left part and on the part after the
  first rise following the peak.  Each o–p pair yields Δa = a_p − a_o and slope
  sl = Δa / (t_p − t_o).  Bursts with Δa < multiburst_bound · max Δa are dropped.

* Burst-weighted activity (Eq. 3):
      Φ[T_i(S)] = Σ_(o,p) sl_op·Δa_op Σ_{t∈T_S^i} I(t ∈ [t_o, t_p]) · SCORE(i)_{T(t)}
  which equals Σ over incoming transfers e from S of a per-edge weight
      w_e = C(i)_{month(t_e)} · Σ_{bursts containing t_e} sl·Δa.
  The time-ordered SCORE is signed; used raw it made Φ signed, so Φ[T_i(V)]
  could approach 0 through cancellation and β = Φ_S/Φ_V left [0, 1]
  (corrected-run Bug 1).  C = `gini_concentration` (normalised standard Gini of
  the month's segment amounts, ∈ [0, 1]) is used as the weight, so every
  w_e ≥ 0 and 0 ≤ Φ_S ≤ Φ_V.  The signed SCORE is still reported per account.
  β_i(S) = Φ[T_i(S)] / Φ[T_i(V)]  (Eq. 4).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class Burst:
    t_o: float          # awakening point time (used for the slope)
    t_p: float          # peak time
    a_o: float
    a_p: float
    t_start: float | None = None   # interval start after the one-bin left extension

    @property
    def start(self) -> float:
        return self.t_o if self.t_start is None else self.t_start

    @property
    def delta(self) -> float:
        return self.a_p - self.a_o

    @property
    def slope(self) -> float:
        dt = self.t_p - self.t_o
        return self.delta / dt if dt > 0 else 0.0

    @property
    def intensity(self) -> float:
        return self.slope * self.delta


def gini_segment_score(amounts: np.ndarray) -> float:
    """SCORE over one month split into d = len(amounts) time-ordered segments."""
    a = np.asarray(amounts, dtype=float)
    d = len(a)
    s = a.sum()
    if d == 0 or s <= 0:
        return 0.0
    j = np.arange(1, d + 1)
    return float(2.0 * (j * a).sum() / (d * s) - (d + 1.0) / d)


def gini_concentration(amounts: np.ndarray) -> float:
    """Normalised Gini coefficient of the d segment amounts of one month, in [0, 1].

    Standard Gini (values sorted ascending):  G = 2Σ j·a_(j) / (dΣa) − (d+1)/d,
    0 for a perfectly even month and (d−1)/d when everything falls in one
    segment; divided by (d−1)/d.  This is the "uneven distribution of
    transaction amounts over time" that DenseFlow+ §4.1 uses the Gini coefficient
    for.  It is non-negative by definition (no absolute value is taken) and does
    not depend on WHERE in the month the concentration happens, so a laundering
    burst right after a hack (which falls in the first segment) is not penalised.
    (An affine rescaling of the time-ordered SCORE was evaluated and rejected: it
    assigns weight 0 to early concentration and silenced β for post-hack bursts.)
    """
    a = np.sort(np.asarray(amounts, dtype=float))
    d = len(a)
    s = a.sum()
    if d <= 1 or s <= 0:
        return 0.0
    j = np.arange(1, d + 1)
    g = 2.0 * (j * a).sum() / (d * s) - (d + 1.0) / d
    return float(min(1.0, max(0.0, g / ((d - 1.0) / d))))


def segments_per_month(month_seconds: float, segment_days: float) -> int:
    return max(1, int(math.ceil(month_seconds / (segment_days * 86400.0))))


def month_scores(times: np.ndarray, amounts: np.ndarray, t_origin: float, month_seconds: float,
                 segment_days: float) -> dict[int, float]:
    """{month index k: SCORE(i)_{T^k}} for the months in which the account is active."""
    if len(times) == 0:
        return {}
    seg = segment_days * 86400.0
    d = max(1, int(math.ceil(month_seconds / seg)))
    k = np.floor((times - t_origin) / month_seconds).astype(int)
    within = (times - t_origin) - k * month_seconds
    j = np.clip(np.floor(within / seg).astype(int), 0, d - 1)
    out: dict[int, float] = {}
    for kk in np.unique(k):
        m = k == kk
        segs = np.zeros(d)
        np.add.at(segs, j[m], amounts[m])
        out[int(kk)] = gini_segment_score(segs)
    return out


def month_concentrations(times: np.ndarray, amounts: np.ndarray, t_origin: float, month_seconds: float,
                         segment_days: float) -> dict[int, float]:
    """{month index k: normalised Gini concentration of the account in month k} (weights for Φ)."""
    if len(times) == 0:
        return {}
    seg = segment_days * 86400.0
    d = max(1, int(math.ceil(month_seconds / seg)))
    k = np.floor((times - t_origin) / month_seconds).astype(int)
    within = (times - t_origin) - k * month_seconds
    j = np.clip(np.floor(within / seg).astype(int), 0, d - 1)
    out: dict[int, float] = {}
    for kk in np.unique(k):
        m = k == kk
        segs = np.zeros(d)
        np.add.at(segs, j[m], amounts[m])
        out[int(kk)] = gini_concentration(segs)
    return out


def _awake_points(xs: np.ndarray, ys: np.ndarray, start: int, out: list[tuple[int, int]], depth: int = 0) -> None:
    """Port of HoloScope recurFindAwakePt (iterative-depth guarded)."""
    if len(ys) <= 1 or len(xs) <= 1 or depth > 200:
        return
    maxidx = int(np.argmax(ys))
    x0, y0, xm, ym = xs[0], ys[0], xs[maxidx], ys[maxidx]
    norm = math.sqrt((ym - y0) ** 2 + (xm - x0) ** 2)
    if maxidx == 0 or norm == 0:
        xaidx = 0
    else:
        xv, yv = xs[:maxidx], ys[:maxidx]
        dts = ((ym - y0) * xv - (xm - x0) * yv + (xm * y0 - ym * x0)) / norm
        xaidx = int(np.argmax(dts))
    out.append((xaidx + start, maxidx + start))
    if xaidx > 0:
        _awake_points(xs[:xaidx], ys[:xaidx], start, out, depth + 1)
    rises = np.argwhere(np.diff(ys[maxidx:]) > 0)
    if len(rises) > 0:
        turn = int(rises[0, 0]) + maxidx
        _awake_points(xs[turn:], ys[turn:], start + turn, out, depth + 1)


def _awakening(xs: np.ndarray, ys: np.ndarray, i: int, p: int) -> int:
    """Awakening point of the peak p inside [i, p]: max distance below the line (i, p)."""
    if p <= i:
        return i
    x0, y0, xm, ym = xs[i], ys[i], xs[p], ys[p]
    norm = math.sqrt((ym - y0) ** 2 + (xm - x0) ** 2)
    if norm == 0:
        return i
    xv, yv = xs[i:p], ys[i:p]
    dts = ((ym - y0) * xv - (xm - x0) * yv + (xm * y0 - ym * x0)) / norm
    return i + int(np.argmax(dts))


def _txspike_points(xs: np.ndarray, ys: np.ndarray, i: int, j: int, out: list[tuple[int, int]], depth: int = 0) -> None:
    """DenseFlow+ Algorithm 1 (TxSpike) on the closed index range [i, j].

    3: if j − i < 2: return
    6: p ← argmax c on [i, j];  7: o ← awakening point;  10: record (o, p)
    11: TxSpike(i, o − 1)
    12: k ← earliest index of the MINIMUM of c on [p+1, j]   (MultiBurst instead
        restarts at the first rise after the peak)
    13: TxSpike(k, j)
    """
    if j - i < 2 or depth > 200:
        return
    p = i + int(np.argmax(ys[i:j + 1]))
    o = _awakening(xs, ys, i, p)
    out.append((o, p))
    if o - 1 > i:
        _txspike_points(xs, ys, i, o - 1, out, depth + 1)
    if p + 1 <= j:
        k = p + 1 + int(np.argmin(ys[p + 1:j + 1]))
        if k > p and k < j:
            _txspike_points(xs, ys, k, j, out, depth + 1)


def txspike(times: np.ndarray, amounts: np.ndarray, bins: str | int = "auto", max_bins: int = 1000,
            multiburst_bound: float = 0.5, algorithm: str = "txspike") -> list[Burst]:
    """Detect amount spikes (awakening point o → peak p) in an account's time series.

    algorithm = "txspike"    DenseFlow+ Alg. 1 (LaunderNet, DenseFlow+)
                "multiburst" HoloScope/MultiBurst recursion (DenseFlow, WWW'24 Eq. 3)
    """
    times = np.asarray(times, dtype=float)
    amounts = np.asarray(amounts, dtype=float)
    if len(times) < 2 or np.ptp(times) <= 0 or amounts.sum() <= 0:
        return []
    edges = np.histogram_bin_edges(times, bins=bins)
    if len(edges) - 1 > max_bins:
        edges = np.linspace(times.min(), times.max(), max_bins + 1)
    hist, edges = np.histogram(times, bins=edges, weights=amounts)
    ys = np.concatenate([[0.0], hist.astype(float)])   # leading zero so a first-bin burst is found
    xs = edges.astype(float)
    pairs: list[tuple[int, int]] = []
    if algorithm == "multiburst":
        _awake_points(xs, ys, 0, pairs)
    elif algorithm == "txspike":
        _txspike_points(xs, ys, 0, len(ys) - 1, pairs)
    else:
        raise ValueError(f"unknown burst algorithm {algorithm!r}")
    if not pairs:
        return []
    bursts = [(l, r, ys[r] - ys[l]) for l, r in pairs if r > l and ys[r] - ys[l] > 0]
    if not bursts:
        return []
    bursts.sort(key=lambda z: z[2], reverse=True)
    top = bursts[0][2]
    out = []
    taken: list[tuple[int, int]] = []
    for l, r, bv in bursts:
        if bv < multiburst_bound * top:
            continue
        nl = max(l - 1, 0)               # extend left bound by one bin (HoloScope sort_extendLeftbd)
        for pl, pr in taken:
            if r >= pr > nl:
                nl = pr
        taken.append((nl, r))
        out.append(Burst(t_o=xs[l], t_p=xs[r], a_o=ys[l], a_p=ys[r], t_start=xs[nl]))
    return out


def burst_edge_weights(times: np.ndarray, bursts: list[Burst]) -> np.ndarray:
    """Σ_{bursts with t ∈ [t_o, t_p]} sl·Δa for every timestamp."""
    w = np.zeros(len(times))
    for b in bursts:
        m = (times >= b.start) & (times <= b.t_p)
        w[m] += b.intensity
    return w
