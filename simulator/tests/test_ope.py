"""Phase 4 checks on the off policy estimators (decision 58)."""
import numpy as np

from sim.ope import cluster_mean, estimates, pdis


def _bandit(n=200_000, seed=0):
    """A one step problem with known values: 3 arms, uniform logging, reward mean depends on x."""
    rng = np.random.default_rng(seed)
    x = rng.random(n)
    arm = rng.integers(1, 4, n)
    mean = np.stack([0.2 + 0.0 * x, 0.1 + 0.5 * x, 0.6 - 0.4 * x], axis=1)
    r = (rng.random(n) < mean[np.arange(n), arm - 1]).astype(float)
    return x, arm, np.full(n, 1 / 3), r, mean


def test_cluster_se_matches_plain_se_with_one_decision_per_episode():
    t = np.random.default_rng(1).normal(size=5000)
    m, se = cluster_mean(t, np.arange(5000), 5000)
    assert abs(m - t.mean()) < 1e-12 and abs(se - t.std(ddof=1) / np.sqrt(5000)) < 1e-12


def test_estimators_recover_the_true_value():
    x, arm, b, r, mean = _bandit()
    n = len(x)
    target = np.where(x < 0.5, 3, 2)                       # best arm by region
    truth = mean[np.arange(n), target - 1].mean()
    pi_log = (target == arm).astype(float)
    for qhat in (mean, np.zeros_like(mean)):               # right model, useless model
        e = estimates(pi_log, qhat[np.arange(n), target - 1], qhat[np.arange(n), arm - 1], r, b, np.arange(n), n)
        for name in ("IPS", "SNIPS", "DR"):
            assert abs(e[name][0] - truth) < 4 * e[name][1]
    good = estimates(pi_log, mean[np.arange(n), target - 1], mean[np.arange(n), arm - 1], r, b, np.arange(n), n)
    assert good["DR"][1] < good["IPS"][1]                  # a correct model reduces variance
    assert abs(good["DM"][0] - truth) < 1e-12


def test_pdis_is_exact_when_target_equals_logger():
    rng = np.random.default_rng(3)
    ep = np.repeat(np.arange(100), 5)
    arm = rng.integers(1, 3, 500)
    r = rng.random(500)
    est, ess = pdis(arm, np.ones(500), r, arm, np.ones((500, 2), bool), False, ep, 100)
    assert np.allclose(est, np.bincount(ep, weights=r)) and abs(ess - 100) < 1e-9
