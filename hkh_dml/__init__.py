"""Energy access, climate shocks and household welfare in the Hindu Kush Himalaya.

Companion code to Dev, Brent, Anderson & Thapa, "Evaluating energy access as
adaptive infrastructure: A double machine learning assessment of energy
access, climate shocks, household welfare, and the asymmetric loss pattern
in the Hindu Kush Himalaya", Energy Policy (in press), article 115753.
"""
from .dml import PLRResult, cluster_folds, default_learner, demean_within, fit_plr
from .indices import climate_shock_index, eti_raw, eti_tier, mepi
from .wild_bootstrap import cluster_se, wild_cluster_bootstrap_p

__all__ = ["PLRResult", "cluster_folds", "default_learner", "demean_within", "fit_plr",
           "climate_shock_index", "eti_raw", "eti_tier", "mepi", "cluster_se", "wild_cluster_bootstrap_p"]
__version__ = "1.0.0"
