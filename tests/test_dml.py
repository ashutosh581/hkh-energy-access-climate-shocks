import numpy as np
import pytest
from sklearn.linear_model import LinearRegression

from hkh_dml import cluster_folds, demean_within, fit_plr, wild_cluster_bootstrap_p
from hkh_dml.synthetic import CONTROLS, make_households


def test_folds_never_split_a_district():
    rng = np.random.default_rng(0)
    clusters = np.repeat(np.arange(21), 30)
    folds = cluster_folds(clusters, 5, rng)
    for c in range(21):
        assert len(set(folds[clusters == c])) == 1
    assert len(set(folds)) == 5


def test_within_transformation_removes_group_means():
    g = np.array([0, 0, 1, 1])
    out = demean_within(np.array([1.0, 3.0, 10.0, 20.0]), g)
    assert out.tolist() == [-1.0, 1.0, -5.0, 5.0]


def test_dml_recovers_planted_coefficients_on_synthetic_data():
    df = make_households(n=4000, seed=11)
    ctrl = [c for c in CONTROLS if not c.startswith("country_")]
    treat = {"ETI": df.eti.values, "CSI": df.csi.values, "ETIxCSI": (df.eti * df.csi).values}
    r = fit_plr(df.log_food.values, treat, df[ctrl].values, df.district.values,
                n_partitions=2, bootstrap_reps=0, learner_factory=LinearRegression)
    p = df.attrs["planted"]
    for name, key in [("ETI", "beta1"), ("CSI", "beta2"), ("ETIxCSI", "beta3")]:
        est = r.estimates[name]
        assert abs(est.coef - p[key]) < 3.5 * est.se, (name, est.coef, p[key], est.se)


def test_wild_bootstrap_p_is_large_under_the_null_and_small_with_a_signal():
    rng = np.random.default_rng(3)
    clusters = np.repeat(np.arange(21), 40)
    e = rng.normal(size=clusters.size)
    v_null = rng.normal(size=clusters.size)
    v_sig = 0.5 * e + rng.normal(size=clusters.size)
    assert wild_cluster_bootstrap_p(v_null, e, clusters, reps=299) > 0.05
    assert wild_cluster_bootstrap_p(v_sig, e, clusters, reps=299) < 0.01
    assert 0 <= wild_cluster_bootstrap_p(v_sig, e, clusters, reps=99, weights="webb") <= 1


def test_too_few_clusters_for_the_folds_is_an_error():
    with pytest.raises(ValueError):
        cluster_folds(np.repeat(np.arange(3), 10), 5, np.random.default_rng(0))
