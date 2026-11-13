"""Phase 4 step 4: the hand written distributions behind the hypothesis tests."""
import itertools
import numpy as np

from sim.stats import t_upper, z_upper, wilcoxon_upper, holm, compare


def test_t_and_normal_tails_match_tables():
    assert abs(t_upper(1.729, 19) - 0.05) < 5e-4
    assert abs(t_upper(2.093, 19) - 0.025) < 5e-4
    assert abs(t_upper(-1.0, 19) - 0.8351) < 5e-4
    assert abs(z_upper(1.645) - 0.05) < 5e-4


def test_wilcoxon_matches_brute_force():
    d = np.array([1, -2, 3, -4, 5, 6, -7, 8, 9, 10])
    w = sum(r for r, v in zip(range(1, 11), d) if v > 0)
    brute = sum(1 for k in range(11) for s in itertools.combinations(range(1, 11), k) if sum(s) >= w) / 2 ** 10
    assert abs(wilcoxon_upper(d) - brute) < 1e-12


def test_holm_step_down():
    assert holm([0.01, 0.04, 0.03]) == [True, False, False]
    assert holm([0.01, 0.02, 0.03]) == [True, True, True]


def test_non_inferiority_shift():
    rng = np.random.default_rng(0)
    a = rng.normal(1.0, 0.01, 20)
    b = a + 0.01                                # A is 0.01 worse than B
    r = compare(a, b, a, b + rng.normal(0, 0.001, 20), shift=0.05)
    assert r["p"] < 0.05 and r["diff"] < 0
