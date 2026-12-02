"""Cluster-robust inference for the final DML stage with few clusters.

With 21 district clusters, asymptotic cluster-robust standard errors
over-reject. The paper therefore uses the restricted wild-cluster
bootstrap-t (null imposed, B = 999): Rademacher weights for the 21-cluster
pooled models, Webb's six-point weights for the 5-7-cluster basin models.

Here the bootstrap is applied to the residualised regression v = theta*e + u
from the cross-fitting stage.
"""
from __future__ import annotations

import numpy as np

WEBB = np.array([-np.sqrt(1.5), -1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0, np.sqrt(1.5)])


def cluster_se(v: np.ndarray, e: np.ndarray, theta: float, clusters: np.ndarray) -> float:
    """Cluster-robust SE of theta in v = theta*e + u (with a G/(G-1) correction)."""
    u = v - theta * e
    ids, inv = np.unique(clusters, return_inverse=True)
    g = len(ids)
    s = np.bincount(inv, weights=e * u, minlength=g)       # cluster score sums
    var = (g / (g - 1)) * float(s @ s) / float(e @ e) ** 2
    return float(np.sqrt(var))


def wild_cluster_bootstrap_p(v: np.ndarray, e: np.ndarray, clusters: np.ndarray, *, reps: int = 999,
                             weights: str = "rademacher", seed: int = 42) -> float:
    """Two-sided p-value for H0: theta = 0, restricted WCB-t."""
    v, e = np.asarray(v, float), np.asarray(e, float)
    theta = float(e @ v / (e @ e))
    t_obs = theta / cluster_se(v, e, theta, clusters)
    ids, inv = np.unique(clusters, return_inverse=True)
    rng = np.random.default_rng(seed)
    u0 = v  # residuals under the null theta = 0
    t_star = np.empty(reps)
    for b in range(reps):
        if weights == "rademacher":
            w = rng.choice([-1.0, 1.0], size=len(ids))
        elif weights == "webb":
            w = rng.choice(WEBB, size=len(ids))
        else:
            raise ValueError("weights must be 'rademacher' or 'webb'")
        v_star = u0 * w[inv]
        th = float(e @ v_star / (e @ e))
        t_star[b] = th / cluster_se(v_star, e, th, clusters)
    return float(np.mean(np.abs(t_star) >= abs(t_obs)))
