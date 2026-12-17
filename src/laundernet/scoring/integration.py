"""Suspicion score integration (thesis Eqs. 6–7; DenseFlow+ Eqs. 13–14).

    f_i(S) = Σ_{(j,i)∈E, j∈S} e_ji · b^{α_i(S) + β_i(S) + γ_i(S) − 3}
    g(S)   = (1/|S|) Σ_{i∈S} f_i(S)

`SuspicionModel` precomputes every per-edge quantity once (burst weights,
monthly Gini scores, ratings and their histogram bins) so that α, β, γ and f
can be evaluated for any subset S and updated incrementally when one node is
removed from S (greedy peeling, Algorithm 2).

Normalisation (corrected run — see reports/implementation_audit.md, Bug 1)
--------------------------------------------------------------------------
All reference quantities are computed ONCE on the original universe V when the
model is built and are never recomputed while S shrinks:

* α_i(S) = η_i(S) / η_i(V)                        η_i(V) fixed       ⇒ α ∈ [0, 1]
* β_i(S) = Φ_i(S) / Φ_i(V)  with non-negative edge weights (Gini concentration ∈ [0,1])
                                                   Φ_i(V) fixed       ⇒ β ∈ [0, 1]
                                                   Φ_i(V) = 0 ⇒ β = 0 (no burst activity)
* γ_i(S) = bal·KL / U_i,   U_i = ln(n_i + B)      n_i = ETH transfers into i in V,
                                                   B = number of rating bins
  With the +1 prior every smoothed bin has q_k ≥ 1/(n_C + B), hence
  KL(P‖Q) ≤ ln(n_C + B) ≤ ln(n_i + B), and bal ≤ 1, so γ_raw ≤ U_i and γ ∈ [0, 1]
  for EVERY S ⊆ V.  (The previous max-normaliser was frozen at S = V, where the
  complement is empty and γ is degenerate; on small S, γ_raw exceeded it by orders
  of magnitude and b^{x−3} exploded.)
Clipping to [0, 1] remains only as a safeguard; every clip and every value that
leaves the range by more than `range_tolerance` is recorded in `diagnostics`.

Variants
--------
LaunderNet / DenseFlow+ : TxSpike bursts, Φ weighted by the monthly SCORE (gini_weight=True)
DenseFlow               : MultiBurst bursts, Φ without SCORE weighting (gini_weight=False)
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field, replace
from typing import Any, Iterable

import numpy as np
import pandas as pd

from ..utils.logging import get_logger
from .monetary import gamma_raw, window_ratings
from .temporal import (burst_edge_weights, month_concentrations, month_scores, segments_per_month, txspike)
from .topological import alpha as alpha_fn

log = get_logger("suspicion")


class SuspicionRangeError(AssertionError):
    """A normalised component left [0, 1] beyond tolerance or a value was not finite."""


@dataclass
class SuspicionConfig:
    b: float = 32.0
    month_seconds: float = 30 * 86400.0
    segment_days: float = 4.0
    rating_window_days: float = 2.0
    rating_scope: str = "account"
    rating_bins: list[float] = field(default_factory=lambda: [0.0, 0.2, 0.4, 0.6, 0.8, 1.0000001])
    multiburst_bound: float = 0.5
    burst_bins: Any = "auto"
    burst_algorithm: str = "txspike"        # txspike (LaunderNet, DenseFlow+) | multiburst (DenseFlow)
    normalize_gamma: str = "bound"          # bound (default, see module doc) | none
    clip_beta: bool = True
    range_tolerance: float = 1e-9
    strict: bool = False                     # raise SuspicionRangeError instead of logging
    amount_types: tuple[str, ...] = ("EOA", "INTERNAL")
    topology_types: tuple[str, ...] = ("EOA", "INTERNAL", "TOKEN")
    use_alpha: bool = True
    use_beta: bool = True
    use_gamma: bool = True
    gini_weight: bool = True

    @classmethod
    def from_config(cls, cfg: dict[str, Any], **overrides: Any) -> "SuspicionConfig":
        base = cls(
            b=float(cfg.get("b", 32.0)), month_seconds=float(cfg.get("month_seconds", 2592000)),
            segment_days=float(cfg.get("segment_days", 4)), rating_window_days=float(cfg.get("rating_window_days", 2)),
            rating_scope=str(cfg.get("rating_scope", "account")),
            rating_bins=list(cfg.get("rating_bins", [0.0, 0.2, 0.4, 0.6, 0.8, 1.0000001])),
            multiburst_bound=float(cfg.get("multiburst_bound", 0.5)), burst_bins=cfg.get("burst_bins", "auto"),
            burst_algorithm=str(cfg.get("burst_algorithm", "txspike")),
            normalize_gamma=str(cfg.get("normalize_gamma", "bound")), clip_beta=bool(cfg.get("clip_beta", True)),
            range_tolerance=float(cfg.get("range_tolerance", 1e-9)), strict=bool(cfg.get("strict", False)),
            amount_types=tuple(cfg.get("amount_types", ["EOA", "INTERNAL"])),
            topology_types=tuple(cfg.get("topology_types", ["EOA", "INTERNAL", "TOKEN"])),
        )
        if base.normalize_gamma not in ("bound", "none"):
            raise ValueError("normalize_gamma must be 'bound' or 'none' (the old per-state 'max' was the Bug-1 cause)")
        return replace(base, **overrides)

    @property
    def n_dims(self) -> int:
        return int(self.use_alpha) + int(self.use_beta) + int(self.use_gamma)


class SuspicionModel:
    """Incremental evaluator of α, β, γ, f and g over a directed multigraph."""

    def __init__(self, edges: pd.DataFrame, cfg: SuspicionConfig, nodes: Iterable[str] | None = None,
                 label: str = ""):
        self.cfg = cfg
        self.label = label
        e = edges[(edges["from"] != edges["to"]) & (edges["from"] != "") & (edges["to"] != "")]
        if "is_error" in e.columns:
            e = e[e["is_error"].astype(int) == 0]
        names = set(e["from"]) | set(e["to"]) | set(nodes or [])
        self.nodes: list[str] = sorted(names)
        self.idx = {a: i for i, a in enumerate(self.nodes)}
        n = len(self.nodes)
        self.n = n

        topo = e[e["tx_type"].isin(cfg.topology_types)]
        self.t_src = topo["from"].map(self.idx).to_numpy(np.int64)
        self.t_dst = topo["to"].map(self.idx).to_numpy(np.int64)
        amt = e[e["tx_type"].isin(cfg.amount_types) & (e["value"].astype(float) > 0)]
        self.a_src = amt["from"].map(self.idx).to_numpy(np.int64)
        self.a_dst = amt["to"].map(self.idx).to_numpy(np.int64)
        self.a_ts = amt["timestamp"].to_numpy(float)
        self.a_val = amt["value"].astype(float).to_numpy()
        self.t_origin = float(self.a_ts.min()) if len(self.a_ts) else float(e["timestamp"].min() if len(e) else 0)
        self.d_segments = segments_per_month(cfg.month_seconds, cfg.segment_days)

        # ---- reference quantities on V (frozen) -----------------------------------
        self.eta_V = np.bincount(self.t_dst, minlength=n).astype(float)
        self._precompute_temporal()
        self._precompute_ratings()
        self.n_amt_V = np.bincount(self.a_dst, minlength=n).astype(float)
        self.gamma_bound = np.log(self.n_amt_V + self.n_bins)          # U_i = ln(n_i + B) > 0
        self._freeze_fingerprint()
        self.t_out = self._csr(self.t_src, n)
        self.a_out = self._csr(self.a_src, n)
        self.diagnostics: dict[str, Any] = {"clip_events": Counter(), "range_violations": [], "max_raw": {},
                                            "nonfinite": 0, "checks": 0, "burst_algorithm": cfg.burst_algorithm,
                                            "gini_weight": cfg.gini_weight,
                                            "nodes_with_bursts": sum(1 for v in self.node_bursts.values() if v),
                                            "edges_with_score_weight": int((self.edge_score != 1.0).sum())}
        self.state_ready = False
        log.debug("[%s] model: %d nodes, %d topo edges, %d ETH edges, burst=%s gini=%s", label, n,
                  len(self.t_src), len(self.a_src), cfg.burst_algorithm, cfg.gini_weight)

    # ------------------------------------------------------------------ precompute
    @staticmethod
    def _csr(src: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
        order = np.argsort(src, kind="mergesort")
        counts = np.bincount(src, minlength=n)
        ptr = np.concatenate([[0], np.cumsum(counts)])
        return ptr, order

    def _precompute_temporal(self) -> None:
        cfg = self.cfg
        m = len(self.a_dst)
        self.edge_w = np.zeros(m)
        self.edge_score = np.ones(m)          # Gini concentration weight per edge (1.0 when gini_weight is off)
        self.node_bursts: dict[int, list] = {}
        self.node_month_scores: dict[int, dict[int, float]] = {}     # signed SCORE (reported)
        self.node_month_conc: dict[int, dict[int, float]] = {}       # Gini concentration (weights)
        if m == 0:
            self.phi_V = np.zeros(self.n)
            return
        # monthly Gini SCORE uses all ETH amounts associated with the account (in and out)
        acc_nodes = np.concatenate([self.a_dst, self.a_src])
        acc_ts = np.concatenate([self.a_ts, self.a_ts])
        acc_val = np.concatenate([self.a_val, self.a_val])
        order = np.argsort(acc_nodes, kind="mergesort")
        acc_nodes, acc_ts, acc_val = acc_nodes[order], acc_ts[order], acc_val[order]
        bounds = np.flatnonzero(np.diff(acc_nodes)) + 1
        for chunk in np.split(np.arange(len(acc_nodes)), bounds):
            if len(chunk) == 0:
                continue
            i = int(acc_nodes[chunk[0]])
            self.node_month_scores[i] = month_scores(acc_ts[chunk], acc_val[chunk], self.t_origin,
                                                     cfg.month_seconds, cfg.segment_days)
            self.node_month_conc[i] = month_concentrations(acc_ts[chunk], acc_val[chunk], self.t_origin,
                                                           cfg.month_seconds, cfg.segment_days)
        # bursts on each receiver's incoming ETH series
        order = np.argsort(self.a_dst, kind="mergesort")
        bounds = np.flatnonzero(np.diff(self.a_dst[order])) + 1
        for chunk in np.split(order, bounds):
            if len(chunk) == 0:
                continue
            i = int(self.a_dst[chunk[0]])
            ts, val = self.a_ts[chunk], self.a_val[chunk]
            bursts = txspike(ts, val, bins=cfg.burst_bins, multiburst_bound=cfg.multiburst_bound,
                             algorithm=cfg.burst_algorithm)
            self.node_bursts[i] = bursts
            w = burst_edge_weights(ts, bursts)                 # ≥ 0 (Δa > 0, slope > 0)
            if cfg.gini_weight:
                mc = self.node_month_conc.get(i, {})
                k = np.floor((ts - self.t_origin) / cfg.month_seconds).astype(int)
                sc = np.array([mc.get(int(kk), 0.0) for kk in k])
                self.edge_score[chunk] = sc
                w = w * sc
            self.edge_w[chunk] = w
        if (self.edge_w < 0).any():
            raise SuspicionRangeError("negative burst weight: Φ must be non-negative")
        self.phi_V = np.bincount(self.a_dst, weights=self.edge_w, minlength=self.n)

    def _precompute_ratings(self) -> None:
        cfg = self.cfg
        m = len(self.a_dst)
        self.ratings = np.zeros(m)
        if m:
            win = cfg.rating_window_days * 86400.0
            if cfg.rating_scope == "global":
                self.ratings = window_ratings(self.a_ts, self.a_val, self.t_origin, cfg.month_seconds, win)
            else:
                order = np.argsort(self.a_dst, kind="mergesort")
                bounds = np.flatnonzero(np.diff(self.a_dst[order])) + 1
                for chunk in np.split(order, bounds):
                    if len(chunk):
                        self.ratings[chunk] = window_ratings(self.a_ts[chunk], self.a_val[chunk], self.t_origin,
                                                             cfg.month_seconds, win)
        bins = np.asarray(cfg.rating_bins, dtype=float)
        self.n_bins = len(bins) - 1
        self.edge_bin = np.clip(np.digitize(self.ratings, bins) - 1, 0, self.n_bins - 1)

    def _freeze_fingerprint(self) -> None:
        self._fingerprint = self.normalizer_fingerprint()

    def normalizer_fingerprint(self) -> tuple[float, float, float, float]:
        """Checksums of every reference array; must not change during peeling."""
        return (float(self.eta_V.sum()), float(self.phi_V.sum()), float(self.gamma_bound.sum()),
                float(np.dot(self.eta_V, np.arange(1, self.n + 1))))

    def assert_normalizers_frozen(self) -> None:
        if self.normalizer_fingerprint() != self._fingerprint:
            raise SuspicionRangeError(f"[{self.label}] reference normalisers changed during peeling")

    # ------------------------------------------------------------------ state
    def init_state(self, subset: Iterable[str] | np.ndarray | None = None) -> None:
        n = self.n
        if subset is None:
            S = np.ones(n, dtype=bool)
        elif isinstance(subset, np.ndarray) and subset.dtype == bool:
            S = subset.copy()
        else:
            S = np.zeros(n, dtype=bool)
            for a in subset:
                if a in self.idx:
                    S[self.idx[a]] = True
        self.S = S
        ts_in = S[self.t_src]
        self.eta_S = np.bincount(self.t_dst[ts_in], minlength=n).astype(float)
        as_in = S[self.a_src]
        self.phi_S = np.bincount(self.a_dst[as_in], weights=self.edge_w[as_in], minlength=n)
        self.hist_S = np.zeros((n, self.n_bins))
        self.hist_C = np.zeros((n, self.n_bins))
        np.add.at(self.hist_S, (self.a_dst[as_in], self.edge_bin[as_in]), 1.0)
        np.add.at(self.hist_C, (self.a_dst[~as_in], self.edge_bin[~as_in]), 1.0)
        self.n_amt_S = self.hist_S.sum(1)
        self.n_amt_C = self.hist_C.sum(1)
        self.state_ready = True

    def _gamma_raw(self, i: int) -> tuple[float, float, float]:
        return gamma_raw(self.hist_S[i], self.hist_C[i], self.n_amt_S[i], self.n_amt_C[i])

    def _record(self, comp: str, raw: float, i: int, normalizer: float, context: dict | None) -> float:
        """Range bookkeeping for one normalised component; returns the clipped value."""
        d = self.diagnostics
        d["checks"] += 1
        if not math.isfinite(raw):
            d["nonfinite"] += 1
            self._violation(comp, raw, i, normalizer, context, "non-finite")
            return 0.0
        prev = d["max_raw"].get(comp)
        if prev is None or raw > prev:
            d["max_raw"][comp] = raw
        tol = self.cfg.range_tolerance
        if raw < -tol or raw > 1 + tol:
            self._violation(comp, raw, i, normalizer, context, "outside [0,1]")
        if raw < 0 or raw > 1:
            d["clip_events"][comp] += 1
            return min(1.0, max(0.0, raw))
        return raw

    def _violation(self, comp: str, raw: float, i: int, normalizer: float, context: dict | None, why: str) -> None:
        rec = {"model": self.label, "component": comp, "raw": raw, "normalizer": normalizer,
               "node": self.nodes[i], "reason": why, **(context or {})}
        if len(self.diagnostics["range_violations"]) < 200:
            self.diagnostics["range_violations"].append(rec)
        log.warning("suspicion range violation: %s", rec)
        if self.cfg.strict:
            raise SuspicionRangeError(str(rec))

    def components(self, i: int, context: dict | None = None) -> tuple[float, float, float]:
        a = self._record("alpha", alpha_fn(self.eta_S[i], self.eta_V[i]), i, self.eta_V[i], context)
        pv = self.phi_V[i]
        b_raw = self.phi_S[i] / pv if pv > 0 else 0.0
        b = self._record("beta", b_raw, i, pv, context) if self.cfg.clip_beta else b_raw
        g_raw = self._gamma_raw(i)[0]
        if self.cfg.normalize_gamma == "bound":
            g = self._record("gamma", g_raw / self.gamma_bound[i], i, self.gamma_bound[i], context)
        else:
            g = g_raw
        return a, b, g

    def exponent(self, i: int, context: dict | None = None) -> float:
        a, b, g = self.components(i, context)
        return ((a if self.cfg.use_alpha else 0.0) + (b if self.cfg.use_beta else 0.0)
                + (g if self.cfg.use_gamma else 0.0) - self.cfg.n_dims)

    def f(self, i: int, context: dict | None = None) -> float:
        """f_i(S) = η_i(S) · b^(Σ active dims − k);  0 ≤ b^(…) ≤ 1 by construction."""
        if self.eta_S[i] <= 0:
            return 0.0
        x = self.exponent(i, context)
        factor = self.cfg.b ** x
        if not (0.0 <= factor <= 1.0 + self.cfg.range_tolerance) or not math.isfinite(factor):
            self._violation("exp_factor", factor, i, self.cfg.b, context, "b^(x-k) outside [0,1]")
        val = float(self.eta_S[i] * factor)
        if not math.isfinite(val):
            self._violation("f", val, i, self.eta_S[i], context, "non-finite f")
        return val

    def g(self) -> float:
        members = np.flatnonzero(self.S)
        if len(members) == 0:
            return 0.0
        return float(sum(self.f(int(i)) for i in members) / len(members))

    def remove(self, r: int) -> set[int]:
        """Remove node r from S; returns the set of nodes whose f changed."""
        changed: set[int] = set()
        if not self.S[r]:
            return changed
        self.S[r] = False
        ptr, order = self.t_out
        for k in order[ptr[r]:ptr[r + 1]]:
            i = int(self.t_dst[k])
            self.eta_S[i] -= 1.0
            changed.add(i)
        ptr, order = self.a_out
        for k in order[ptr[r]:ptr[r + 1]]:
            i = int(self.a_dst[k])
            bn = int(self.edge_bin[k])
            self.phi_S[i] -= self.edge_w[k]
            if self.phi_S[i] < 0 and self.phi_S[i] > -1e-9 * max(1.0, self.phi_V[i]):
                self.phi_S[i] = 0.0                       # floating-point residue only
            self.hist_S[i, bn] -= 1.0
            self.hist_C[i, bn] += 1.0
            self.n_amt_S[i] -= 1.0
            self.n_amt_C[i] += 1.0
            changed.add(i)
        changed.discard(r)
        return {i for i in changed if self.S[i]}

    def diagnostics_summary(self) -> dict[str, Any]:
        d = self.diagnostics
        return {"checks": d["checks"], "clip_events": dict(d["clip_events"]), "max_raw": d["max_raw"],
                "range_violations": len(d["range_violations"]), "nonfinite": d["nonfinite"],
                "first_violations": d["range_violations"][:10], "burst_algorithm": d["burst_algorithm"],
                "gini_weight": d["gini_weight"], "nodes_with_bursts": d["nodes_with_bursts"],
                "edges_with_score_weight": d["edges_with_score_weight"],
                "gamma_normalisation": self.cfg.normalize_gamma}

    # ------------------------------------------------------------------ reporting
    def score_table(self) -> pd.DataFrame:
        """Every score with the inputs it was computed from (traceability)."""
        rows = []
        for i, a in enumerate(self.nodes):
            al, be, ga = self.components(i)
            graw, bal, kl = self._gamma_raw(i)
            bursts = self.node_bursts.get(i, [])
            ms = self.node_month_scores.get(i, {})
            rows.append({
                "address": a, "in_S": bool(self.S[i]),
                "eta_S": self.eta_S[i], "eta_V": self.eta_V[i], "alpha": al,
                "phi_S": self.phi_S[i], "phi_V": self.phi_V[i], "beta_raw": (self.phi_S[i] / self.phi_V[i]) if self.phi_V[i] > 0 else 0.0,
                "n_bursts": len(bursts), "max_burst_intensity": max((b.intensity for b in bursts), default=0.0),
                "months_active": len(ms), "mean_month_score": float(np.mean(list(ms.values()) or [0.0])),
                "mean_month_concentration": float(np.mean(list(self.node_month_conc.get(i, {}).values()) or [0.0])),
                "beta": be,
                "amount_in_from_S": self.n_amt_S[i], "amount_in_from_complement": self.n_amt_C[i],
                "rating_hist_S": "|".join(str(int(v)) for v in self.hist_S[i]),
                "rating_hist_complement": "|".join(str(int(v)) for v in self.hist_C[i]),
                "bal": bal, "kl": kl, "gamma_raw": graw, "gamma_bound": self.gamma_bound[i], "gamma": ga,
                "exp_factor": self.cfg.b ** self.exponent(i) if self.eta_S[i] > 0 else 0.0,
                "f": self.f(i),
            })
        df = pd.DataFrame(rows)
        if len(df):
            df = df.sort_values("f", ascending=False).reset_index(drop=True)
            df["rank"] = np.arange(1, len(df) + 1)
        return df
