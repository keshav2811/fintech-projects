import numpy as np
import pandas as pd
import pytest
from scipy.stats import ks_2samp

from train import clean, ks_statistic, to_score


def test_ks_matches_scipy():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 2000)
    p = np.clip(rng.normal(0.4 + 0.2 * y, 0.2), 0, 1)
    assert ks_statistic(y, p)[0] == pytest.approx(ks_2samp(p[y == 1], p[y == 0]).statistic)


def test_score_scaling():
    assert to_score(1 / 21) == pytest.approx(600)   # 20:1 odds
    assert to_score(1 / 41) == pytest.approx(620)   # 40:1 odds, 20 points more


def test_clean_removes_impossible_values():
    df = pd.DataFrame({"person_age": [22, 144, 30, 30], "person_emp_length": [123.0, 4, 5, 5]})
    out = clean(df)
    assert out["person_age"].tolist() == [22, 30]
    assert np.isnan(out["person_emp_length"][0]) and out["person_emp_length"][1] == 5
