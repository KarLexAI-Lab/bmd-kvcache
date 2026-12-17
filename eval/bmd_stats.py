# Copyright 2026 KarLex AI, Inc. Licensed under the Apache License, Version 2.0.
"""Paired cluster bootstrap of a mean difference.

paired_cluster_bootstrap(a, b, clusters=None, B=10000, alpha=0.05, seed=0, method="percentile") returns
mean(a) - mean(b) over items with a confidence interval. Scores are float arrays [n_items] or [n_items, K];
K samples per item are averaged first. Each resample draws items (or clusters of items) with replacement, and
the statistic is the mean paired difference over the drawn items. "percentile" gives the (alpha/2, 1 - alpha/2)
quantiles; "bca" gives Efron's bias-corrected and accelerated interval with a jackknife over clusters.
"""

from __future__ import annotations

from dataclasses import dataclass
from statistics import NormalDist

import numpy as np


@dataclass
class DiffCI:
    estimate: float
    lo: float
    hi: float
    n_items: int
    B: int
    method: str


def _z(p: float) -> float:
    return NormalDist().inv_cdf(p)


def item_means(x: np.ndarray, *, name: str = "scores") -> np.ndarray:
    """Per-item mean over the K samples ([n] or [n, K] -> [n] float64); ValueError on NaN, inf or a bad shape."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2 or arr.shape[1] == 0:
        raise ValueError(f"{name}: expected [n_items] or [n_items, K] scores, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name}: NaN/inf scores (failures must be scored 0, never dropped)")
    return arr.mean(axis=1)


def _paired_diffs(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    da, db = item_means(a, name="a"), item_means(b, name="b")
    if da.shape != db.shape:
        raise ValueError(f"paired arrays must cover the same items: {da.shape[0]} vs {db.shape[0]}")
    if da.size == 0:
        raise ValueError("no items")
    return da - db


def _cluster_index(clusters: np.ndarray | None, n: int) -> list[np.ndarray]:
    if clusters is None:
        return [np.array([i]) for i in range(n)]
    c = np.asarray(clusters)
    if c.shape != (n,):
        raise ValueError(f"clusters must have shape ({n},), got {c.shape}")
    _, inverse = np.unique(c, return_inverse=True)
    return [np.flatnonzero(inverse == g) for g in range(inverse.max() + 1)]


def _bootstrap_stats(d: np.ndarray, clusters: np.ndarray | None, B: int, seed: int) -> np.ndarray:
    """B bootstrap means of d (clusters resampled with replacement; each draw averages all items of its clusters)."""
    rng = np.random.default_rng(seed)
    n = d.shape[0]
    if clusters is None:
        idx = rng.integers(0, n, size=(B, n))
        return d[idx].mean(axis=1)
    groups = _cluster_index(clusters, n)
    sums = np.array([d[g].sum() for g in groups])
    sizes = np.array([len(g) for g in groups], dtype=np.float64)
    draw = rng.integers(0, len(groups), size=(B, len(groups)))
    return sums[draw].sum(axis=1) / sizes[draw].sum(axis=1)


def _bca(d: np.ndarray, clusters: np.ndarray | None, boot: np.ndarray, est: float, alpha: float) -> tuple[float, float]:
    groups = _cluster_index(clusters, d.shape[0])
    total, count = d.sum(), float(d.shape[0])
    jack = np.array([(total - d[g].sum()) / (count - len(g)) for g in groups if count - len(g) > 0])
    prop = np.clip(np.mean(boot < est) + 0.5 * np.mean(boot == est), 1e-12, 1 - 1e-12)
    z0 = _z(float(prop))
    mean_j = jack.mean() if jack.size else est
    num = np.sum((mean_j - jack) ** 3)
    den = 6.0 * np.sum((mean_j - jack) ** 2) ** 1.5
    acc = float(num / den) if den > 0 else 0.0
    out = []
    for q in (alpha / 2, 1 - alpha / 2):
        zq = _z(q)
        adj = NormalDist().cdf(z0 + (z0 + zq) / (1 - acc * (z0 + zq)))
        out.append(float(np.quantile(boot, min(max(adj, 0.0), 1.0))))
    return out[0], out[1]


def paired_cluster_bootstrap(a: np.ndarray, b: np.ndarray, *, clusters: np.ndarray | None = None, B: int = 10000,
                             alpha: float = 0.05, seed: int = 0, method: str = "percentile") -> DiffCI:
    """a, b: float [n_items, K] scores (NaN never allowed: failures are 0); returns mean(a) - mean(b) with CI.
    clusters: optional [n_items] labels (task / subject); method "percentile" (default) or "bca"."""
    if method not in ("percentile", "bca"):
        raise ValueError(f"method must be 'percentile' or 'bca', got {method!r}")
    d = _paired_diffs(a, b)
    est = float(d.mean())
    boot = _bootstrap_stats(d, clusters, B, seed)
    if method == "bca":
        lo, hi = _bca(d, clusters, boot, est, alpha)
    else:
        lo, hi = (float(v) for v in np.quantile(boot, [alpha / 2, 1 - alpha / 2]))
    return DiffCI(estimate=est, lo=lo, hi=hi, n_items=int(d.shape[0]), B=int(B), method=method)
