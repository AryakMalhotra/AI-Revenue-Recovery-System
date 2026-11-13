"""Phase 4 Layer 3 checks (decision 55)."""
import numpy as np

from sim.layer3 import OBSERVABLE, Scaler, sufficient_stats, ridge, ips_weights, Layer3


def test_layer3_reads_only_observable_columns():
    """The answer key columns stored in the log must never reach Layer 3."""
    assert "expected_reward" not in OBSERVABLE and "chance" not in OBSERVABLE


def test_ridge_recovers_a_known_line():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(20000, 29))
    arm = rng.integers(1, 9, size=20000)
    true = rng.normal(size=(8, 30))
    sc = Scaler.fit(x)
    z = sc(x)
    r = np.einsum("ij,ij->i", z, true[arm - 1]) + rng.normal(scale=0.1, size=20000)
    A, b, n = sufficient_stats(z, arm, r)
    theta = ridge(A, b)
    assert np.abs(theta - true).max() < 0.02 and n.sum() == 20000


def test_ips_weights_mean_one_per_action_and_clipped():
    arm = np.array([1, 1, 2, 2, 2])
    w = ips_weights(arm, np.array([0.05, 0.5, 0.2, 0.2, 0.9]))
    for a in (1, 2):
        assert abs(w[arm == a].mean() - 1) < 1e-12
    assert w.max() / w[arm == 1].min() < 10.0 + 1e-9


def test_greedy_only_picks_allowed_actions():
    sc = Scaler(np.zeros(29), np.ones(29))
    theta = np.zeros((8, 30))
    theta[6, -1] = 5.0                    # action 7 looks best everywhere
    pol = Layer3(sc, theta).greedy()
    assert pol({"x": np.zeros(29), "allowed": [1, 2, 7]}, None)[0] == 7
    assert pol({"x": np.zeros(29), "allowed": [1, 2, 3]}, None)[0] == 1    # tie at 0: lowest number
