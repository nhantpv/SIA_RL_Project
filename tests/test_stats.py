import numpy as np
import pytest

from src.eval.stats import (bootstrap_ci, diff_ci, intervals_overlap, iqm, mann_whitney_p,
                            prob_improvement, spearman_ci, summarize, wilson_interval)


def test_iqm():
    assert iqm([1, 2, 3, 4, 100]) == 3.0
    assert iqm([1, 2, 3]) == 2.0
    assert iqm([0, 0, 10, 10, 10, 10, 20, 20]) == 10.0
    assert iqm([7]) == 7.0


def test_bootstrap_ci_of_three_values_is_min_max():
    assert bootstrap_ci([0.1, 0.2, 0.6]) == pytest.approx((0.1, 0.6))


def test_bootstrap_ci_is_seeded_and_brackets_the_mean():
    x = np.random.default_rng(1).normal(size=200)
    lo, hi = bootstrap_ci(x)
    assert (lo, hi) == bootstrap_ci(x)
    assert lo < x.mean() < hi and hi - lo < 0.4


def test_summarize():
    s = summarize([1, 2, 3, 4, 100])
    assert (s["n"], s["mean"], s["iqm"]) == (5, 22.0, 3.0)
    assert s["std"] == pytest.approx(np.std([1, 2, 3, 4, 100], ddof=1))
    assert s["ci_low"] <= 3.0 <= s["ci_high"]
    one = summarize([0.2])
    assert [one[k] for k in ("n", "mean", "std", "iqm", "ci_low", "ci_high")] == [1, 0.2, 0.0, 0.2, 0.2, 0.2]


def test_wilson_interval():
    lo, hi = wilson_interval(0, 50)
    assert lo == pytest.approx(0.0, abs=1e-12) and hi == pytest.approx(0.0713, abs=1e-3)
    assert wilson_interval(25, 50) == pytest.approx((0.3664, 0.6336), abs=1e-3)


def test_prob_improvement_and_mann_whitney():
    assert prob_improvement([3, 4, 5], [1, 2, 3]) == pytest.approx(8.5 / 9)
    assert mann_whitney_p([1, 2, 3], [4, 5, 6]) == pytest.approx(0.1)
    assert mann_whitney_p([1, 2, 3, 4, 5], [6, 7, 8, 9, 10]) == pytest.approx(2 / 252)
    assert mann_whitney_p([1, 1], [1, 1]) == 1.0


def test_diff_ci():
    x, y = [0.30, 0.40, 0.50, 0.45, 0.35], [0.10, 0.20, 0.30, 0.25, 0.15]
    assert diff_ci(x, y, paired=True) == pytest.approx((0.2, 0.2, 0.2))
    d, lo, hi = diff_ci(x, y, paired=False)
    assert d == pytest.approx(0.2) and 0 < lo < 0.2 < hi
    assert diff_ci([0.5], [0.2], paired=True) == pytest.approx((0.3, 0.3, 0.3))


def test_intervals_overlap():
    assert intervals_overlap((0.1, 0.3), (0.3, 0.5)) is True
    assert intervals_overlap((0.1, 0.3), (0.31, 0.5)) is False


def test_spearman_ci():
    w, groups = [0.5, 1, 2, 5, 10] * 3, [0] * 5 + [1] * 5 + [2] * 5
    falling = [0.5, 0.4, 0.3, 0.2, 0.1, 0.55, 0.45, 0.35, 0.25, 0.15, 0.6, 0.5, 0.4, 0.3, 0.2]
    rho, lo, hi = spearman_ci(w, falling, groups)
    assert rho < -0.8 and hi < 0
    assert all(np.isnan(v) for v in spearman_ci(w, [0.0] * 15, groups))
