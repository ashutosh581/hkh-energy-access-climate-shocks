"""Partially linear Double Machine Learning with cluster-indexed cross-fitting.

What the paper estimates (Section 4.2, Eq. 4):

    Y = b1*ETI + b2*CSI + b3*(ETI x CSI) + g(X) + mu_district + e

* Y: log(1 + monthly food consumption value).
* District fixed effects: Y, treatments and controls are demeaned within
  district before cross-fitting.
* Each treatment coefficient is estimated in its own partially linear model
  in which the other treatment terms join the controls, using the same folds
  (as in the DoubleML package).
* Nuisance functions E[Y|X] and E[D|X]: LASSO, penalty by 5-fold CV inside
  each training sample.
* Cross-fitting folds are formed from whole districts (21 districts -> 5
  folds), so a district is never in both training and test data.
* DML2 pooling of the cross-fitted scores; repeated random partitions
  aggregated by the median (Chernozhukov et al., 2018).
* Inference: restricted wild-cluster bootstrap-t (see wild_bootstrap.py),
  because 21 clusters are too few for asymptotic cluster-robust errors.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from sklearn.base import RegressorMixin, clone
from sklearn.linear_model import LassoCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .wild_bootstrap import cluster_se, wild_cluster_bootstrap_p


def default_learner(seed: int = 0) -> RegressorMixin:
    """Standardised LASSO with the penalty chosen by 5-fold CV (the paper's primary learner)."""
    return make_pipeline(StandardScaler(), LassoCV(cv=5, random_state=seed, max_iter=5000))


def demean_within(a: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Subtract group means (the within transformation for district fixed effects)."""
    a = np.asarray(a, dtype=float)
    out = a.copy()
    for g in np.unique(groups):
        idx = groups == g
        out[idx] = a[idx] - a[idx].mean(axis=0)
    return out


def cluster_folds(clusters: np.ndarray, n_folds: int, rng: np.random.Generator) -> np.ndarray:
    """Assign whole clusters to folds at random; returns a fold id per observation."""
    ids = np.unique(clusters)
    if len(ids) < n_folds:
        raise ValueError(f"{len(ids)} clusters cannot fill {n_folds} folds")
    shuffled = rng.permutation(ids)
    fold_of = {c: i % n_folds for i, c in enumerate(shuffled)}
    return np.array([fold_of[c] for c in clusters])


@dataclass
class Estimate:
    name: str
    coef: float
    se: float
    wcb_p: float | None
    partitions: int
    coefs_by_partition: list[float] = field(default_factory=list)


@dataclass
class PLRResult:
    estimates: dict[str, Estimate]
    n_obs: int
    n_clusters: int
    fixed_effects: bool

    def summary(self) -> str:
        rows = [f"{'term':<12}{'coef':>11}{'SE':>10}{'WCB p':>9}"]
        for e in self.estimates.values():
            p = "" if e.wcb_p is None else f"{e.wcb_p:.3f}"
            rows.append(f"{e.name:<12}{e.coef:>+11.5f}{e.se:>10.5f}{p:>9}")
        fe = "district FE (within)" if self.fixed_effects else "no fixed effects"
        rows.append(f"N = {self.n_obs}, clusters = {self.n_clusters}, {fe}")
        return "\n".join(rows)


def _crossfit_residuals(y, d, X, folds, learner_factory):
    """Out-of-fold residuals v = y - g(X), e = d - m(X)."""
    v = np.empty_like(y)
    e = np.empty_like(d)
    for k in np.unique(folds):
        te, tr = folds == k, folds != k
        g = clone(learner_factory()).fit(X[tr], y[tr])
        m = clone(learner_factory()).fit(X[tr], d[tr])
        v[te] = y[te] - g.predict(X[te])
        e[te] = d[te] - m.predict(X[te])
    return v, e


def fit_plr(y: np.ndarray, treatments: dict[str, np.ndarray], X: np.ndarray, clusters: np.ndarray, *,
            fixed_effects: bool = True, n_folds: int = 5, n_partitions: int = 20, seed: int = 42,
            learner_factory: Callable[[], RegressorMixin] | None = None,
            bootstrap_reps: int = 999, weights: str = "rademacher") -> PLRResult:
    """Estimate each treatment's coefficient by cluster-cross-fitted PLR-DML.

    ``treatments`` maps names to arrays, e.g. {"ETI": eti, "CSI": csi, "ETIxCSI": eti*csi}.
    Set ``bootstrap_reps=0`` to skip the wild-cluster bootstrap.
    """
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    clusters = np.asarray(clusters)
    names = list(treatments)
    T = np.column_stack([np.asarray(treatments[n], dtype=float) for n in names])
    if fixed_effects:
        y, T, X = demean_within(y, clusters), demean_within(T, clusters), demean_within(X, clusters)
        X = X[:, X.std(axis=0) > 1e-12]          # drop controls absorbed by the fixed effects
    learner_factory = learner_factory or (lambda: default_learner(seed))
    rng = np.random.default_rng(seed)
    partitions = [cluster_folds(clusters, n_folds, rng) for _ in range(n_partitions)]

    estimates = {}
    for j, name in enumerate(names):
        d = T[:, j]
        controls = np.column_stack([X, np.delete(T, j, axis=1)]) if T.shape[1] > 1 else X
        coefs, ses, resid = [], [], []
        for folds in partitions:
            v, e = _crossfit_residuals(y, d, controls, folds, learner_factory)
            theta = float(e @ v / (e @ e))                     # DML2: pooled orthogonal score
            coefs.append(theta)
            ses.append(cluster_se(v, e, theta, clusters))
            resid.append((v, e))
        coefs_a, ses_a = np.array(coefs), np.array(ses)
        theta = float(np.median(coefs_a))
        se = float(np.median(np.sqrt(ses_a**2 + (coefs_a - theta) ** 2)))   # median aggregation
        p = None
        if bootstrap_reps:
            k = int(np.argmin(np.abs(coefs_a - theta)))     # partition closest to the median
            v, e = resid[k]
            p = wild_cluster_bootstrap_p(v, e, clusters, reps=bootstrap_reps, weights=weights, seed=seed)
        estimates[name] = Estimate(name, theta, se, p, n_partitions, coefs)
    return PLRResult(estimates, n_obs=len(y), n_clusters=len(np.unique(clusters)), fixed_effects=fixed_effects)
