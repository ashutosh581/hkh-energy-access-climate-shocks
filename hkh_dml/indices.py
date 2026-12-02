"""The paper's three household measures (Section 3).

* MEPI - Multidimensional Energy Poverty Index (Alkire-Foster dual cutoff):
  deprived on a dimension when its score is <= 1; energy-poor when deprived
  on at least k = 2/3 of the three equally weighted dimensions.
* ETI - Energy Tier Index: each household is scored 0-4 on cooking fuel
  (Multi-Tier Framework), lighting source and daily electricity hours.
  ETI_raw is the mean of the available scores; tiers 1-5 are quintile groups
  with upper-inclusive cut-points 1.333, 2.000, 2.333 and 2.667.
* CSI - Climate Shock Index: CSI = n * s / 40 * 100, where n is the number of
  climate-linked events reported over five years (0-8) and s the peak
  self-rated severity (1-5). 40 is the maximum attainable n * s.
"""
from __future__ import annotations

import numpy as np

ETI_CUTPOINTS = (1.333, 2.000, 2.333, 2.667)
CSI_MAX_RAW = 40.0          # P_nn: 8 events x severity 5
MEPI_CUTOFF = 2 / 3         # Alkire-Foster k


def eti_raw(cooking, lighting, electricity) -> np.ndarray:
    """Mean of the available 0-4 scores (NaN = item missing)."""
    scores = np.column_stack([np.asarray(a, dtype=float) for a in (cooking, lighting, electricity)])
    if np.nanmin(scores) < 0 or np.nanmax(scores) > 4:
        raise ValueError("energy scores must lie in 0-4")
    with np.errstate(invalid="ignore"):
        return np.nanmean(scores, axis=1)


def eti_tier(raw) -> np.ndarray:
    """Tier 1-5 from ETI_raw using the paper's upper-inclusive cut-points."""
    raw = np.asarray(raw, dtype=float)
    # small tolerance so 4/3 and 7/3 land in the tier the paper assigns
    return 1 + np.searchsorted(np.array(ETI_CUTPOINTS) + 1e-3, raw, side="left")


def climate_shock_index(n_events, peak_severity) -> np.ndarray:
    """CSI in [0, 100]. Households with no climate-linked event score 0."""
    n = np.asarray(n_events, dtype=float)
    s = np.asarray(peak_severity, dtype=float)
    if (n < 0).any() or (n > 8).any():
        raise ValueError("n_events must be 0-8")
    s = np.where(n == 0, 0.0, s)
    if ((s < 1) & (n > 0)).any() or (s > 5).any():
        raise ValueError("peak_severity must be 1-5 for households with events")
    return n * s / CSI_MAX_RAW * 100.0


def mepi(cooking, lighting, electricity, k: float = MEPI_CUTOFF) -> np.ndarray:
    """1 if multidimensionally energy-poor (deprived on >= k of the dimensions)."""
    dep = np.column_stack([np.asarray(a, dtype=float) <= 1 for a in (cooking, lighting, electricity)])
    return (dep.mean(axis=1) >= k - 1e-12).astype(int)
