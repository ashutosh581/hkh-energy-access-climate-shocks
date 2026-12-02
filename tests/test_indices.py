import numpy as np
import pytest

from hkh_dml import climate_shock_index, eti_raw, eti_tier, mepi


def test_csi_formula_and_range():
    assert climate_shock_index([8], [5])[0] == 100.0          # maximum: 8 events x severity 5
    assert climate_shock_index([0], [0])[0] == 0.0
    assert climate_shock_index([3], [4])[0] == pytest.approx(30.0)  # 3*4/40*100


def test_csi_rejects_out_of_range_inputs():
    with pytest.raises(ValueError):
        climate_shock_index([9], [3])
    with pytest.raises(ValueError):
        climate_shock_index([2], [6])


def test_eti_tier_cutpoints_are_upper_inclusive():
    raw = np.array([0, 1.0, 4 / 3, 1.5, 2.0, 7 / 3, 8 / 3, 3.0, 4.0])
    assert eti_tier(raw).tolist() == [1, 1, 1, 2, 2, 3, 4, 5, 5]


def test_eti_raw_uses_available_items():
    r = eti_raw([1, 4], [np.nan, 4], [2, 4])
    assert r[0] == pytest.approx(1.5) and r[1] == 4.0


def test_mepi_dual_cutoff():
    # deprived on 2 of 3 dimensions -> poor; on 1 of 3 -> not poor
    assert mepi([1], [0], [4])[0] == 1
    assert mepi([1], [3], [4])[0] == 0
