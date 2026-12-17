"""Monetary suspicion (thesis RP1 SP2-iii, Eq. 5; DenseFlow+ Eqs. 8–12).

Transaction rating (2-day window, d = 2):
    R(i, j, a, t) = A([t − d, t + d]) / A(τ(t))
A(·) = sum of transfer amounts in a time set, τ(t) = the monthly slice that
contains t.  `rating_scope="account"` sums over the receiving account's ETH
transfers (default); `"global"` over every ETH transfer of the network.

    γ_i(S) = bal · KL[R_i(S) ‖ R_i(V∖S)]
    bal    = min(η_i(S)/η_i(V∖S), η_i(V∖S)/η_i(S))

R_i(S) is the histogram (over `rating_bins`) of ratings of transfers into i
from S.  Numerical safeguards follow the DenseFlow reference implementation
(HoloScope `suspratedivergence`): +1 multinomial prior on every histogram bin
(no zero probabilities) and +1 on both counts in `bal`.
"""
from __future__ import annotations

import numpy as np


def window_ratings(times: np.ndarray, amounts: np.ndarray, t_origin: float, month_seconds: float,
                   window_seconds: float) -> np.ndarray:
    """R for each transfer of one series (times/amounts arrays, same length)."""
    n = len(times)
    if n == 0:
        return np.zeros(0)
    order = np.argsort(times, kind="mergesort")
    ts, am = times[order], amounts[order]
    csum = np.concatenate([[0.0], np.cumsum(am)])
    lo = np.searchsorted(ts, ts - window_seconds, side="left")
    hi = np.searchsorted(ts, ts + window_seconds, side="right")
    win = csum[hi] - csum[lo]
    k = np.floor((ts - t_origin) / month_seconds)
    mlo = np.searchsorted(ts, t_origin + k * month_seconds, side="left")
    mhi = np.searchsorted(ts, t_origin + (k + 1) * month_seconds, side="left")
    month = csum[mhi] - csum[mlo]
    r = np.divide(win, month, out=np.zeros(n), where=month > 0)
    # the window may cross a month boundary -> clip to [0, 1] as a proportion
    r = np.clip(r, 0.0, 1.0)
    out = np.empty(n)
    out[order] = r
    return out


def kl_smoothed(p_counts: np.ndarray, q_counts: np.ndarray) -> float:
    """KL(P‖Q) with a +1 prior on every bin (never divides by zero, never log(0))."""
    p = np.asarray(p_counts, dtype=float) + 1.0
    q = np.asarray(q_counts, dtype=float) + 1.0
    p /= p.sum()
    q /= q.sum()
    return float(np.sum(p * np.log(p / q)))


def balance_factor(n_in_s: float, n_in_c: float) -> float:
    s, o = float(n_in_s) + 1.0, float(n_in_c) + 1.0
    return min(s / o, o / s)


def gamma_raw(hist_s: np.ndarray, hist_c: np.ndarray, n_s: float, n_c: float) -> tuple[float, float, float]:
    """Return (γ, bal, KL) for one account."""
    if n_s <= 0 and n_c <= 0:
        return 0.0, 0.0, 0.0
    kl = kl_smoothed(hist_s, hist_c)
    bal = balance_factor(n_s, n_c)
    return bal * kl, bal, kl
