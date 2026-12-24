import numpy as np
import pandas as pd
import pytest

from train import best_threshold, cost_curve, time_split, total_cost


def test_cost_counts_missed_fraud_and_reviews():
    # one fraud of 100 missed, two alerts at 5 each
    assert total_cost([1, 1, 0], [100, 50, 20], [False, True, True]) == 110


def test_cost_curve_matches_brute_force_including_ties():
    rng = np.random.default_rng(0)
    y, amount = rng.integers(0, 2, 300), rng.uniform(1, 50, 300).round(2)
    p = rng.integers(0, 20, 300) / 20
    thresholds, costs = cost_curve(y, amount, p)
    brute = [total_cost(y, amount, p >= t) for t in thresholds]
    np.testing.assert_allclose(costs, brute)
    assert total_cost(y, amount, p >= best_threshold(y, amount, p)) == pytest.approx(min(costs))


def test_split_never_trains_on_the_future():
    a, b, c = time_split(pd.DataFrame({"Time": range(100)}))
    assert a.Time.max() < b.Time.min() and b.Time.max() < c.Time.min()
    assert len(a) + len(b) + len(c) == 100
