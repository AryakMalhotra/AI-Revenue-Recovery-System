"""Decision 60 checks: reason codes, the exact posterior, the Newton classifier, temperature scaling,
and that World B changes nothing in a scenario except the code, q, the p_ features and the helpers."""
import numpy as np
import pytest

from sim.config import load
from sim.features import CAUSES, METHODS, ALL
from sim.generator import Generator
from sim import layer2 as L


@pytest.fixture(scope="module")
def world():
    cfg = load("config/simulator.yaml")
    return cfg, Generator(cfg), L.load_l2()


def dummy_clf(n_dist=4):
    d = len(L.CODES) + 3 + 3 + 3 + n_dist + 1
    return L.SoftmaxClassifier(np.zeros((d, 5)), 1.0, np.zeros(n_dist), np.ones(n_dist))


def test_belief_mean_equals_prior(world):
    """E[q | method, day] = prior: what makes the exact posterior valid."""
    _, gen, _ = world
    rng = np.random.default_rng(3)
    for m, day in (("upi_autopay", 3), ("card", 12), ("enach", 25)):
        prior = gen._prior(m, day)
        q = np.array([gen._layer2(rng, prior, gen.lam) for _ in range(20000)])
        se = q.std(axis=0) / np.sqrt(len(q)) + 1e-12
        assert np.all(np.abs(q.mean(axis=0) - prior) <= 4 * se + 1e-9)


def test_likelihood_and_posterior(world):
    _, gen, l2 = world
    for m in METHODS:
        Lm = L.likelihood(m, 0.35, l2)
        assert np.allclose(Lm.sum(axis=1), 1)
        assert Lm[L.DNH, L.generic_code(m)] == 1.0
        prior = gen._prior(m, 10)
        for c in range(6):
            if c == L.DNH or prior[c] == 0:
                continue
            post = L.posterior(prior, m, L.specific_code(c, l2), 0.35, l2)
            assert post[c] == pytest.approx(1.0)                      # a specific code names its cause
        post = L.posterior(prior, m, L.generic_code(m), 0.35, l2)
        assert post.sum() == pytest.approx(1.0)


def test_posterior_matches_simulated_frequencies(world):
    """Bayes check by simulation: among card failures on one day with the generic code, the true
    cause frequencies match the exact posterior."""
    _, gen, l2 = world
    rng = np.random.default_rng(5)
    prior = gen._prior("card", 20)
    causes = []
    for s in range(60000):
        q = gen._layer2(rng, prior, gen.lam)
        c = int(rng.choice(6, p=q / q.sum()))
        if L.draw_code(s, c, "card", 0.35, l2) == L.generic_code("card"):
            causes.append(c)
    freq = np.bincount(causes, minlength=6) / len(causes)
    post = L.posterior(prior, "card", L.generic_code("card"), 0.35, l2)
    se = np.sqrt(post * (1 - post) / len(causes))
    assert np.all(np.abs(freq - post) <= 4 * se + 1e-9)


def test_world_b_changes_only_layer2(world):
    cfg, gen, l2 = world
    gb = L.CodedGenerator(cfg, dummy_clf(), l2)
    changed = {f"p_{c}" for c in CAUSES} | {"p_soft_x_months"}
    for s in (5_000_000, 5_000_001, 1_000_123):
        a, b = gen.scenario(s), gb.scenario(s)
        for k in ("bill", "method", "true_cause", "hidden_type", "day_of_month", "monthly_churn"):
            assert a[k] == b[k]
        assert np.allclose(a["q"], b["q_latent"])
        for k in ALL:
            if k not in changed:
                assert a["features"][k] == b["features"][k], k
        assert b["q"][b["cause_idx"]] > 0                              # the posterior never rules out the truth
        assert b["code"] in L.CODES
        c = gb.scenario(s)
        assert c["code"] == b["code"] and np.allclose(c["q"], b["q"])  # reproducible


def test_design_uses_visible_inputs_only(world):
    _, _, l2 = world
    X, mu, sd = L.design([0, 5, 6], [1, 1, 0], [3, 12, 28], np.ones((3, 4)), l2)
    assert X.shape == (3, 21) and np.all(X[:, -1] == 1)
    assert X[0, 10:16].sum() == 0                                      # specific code: no generic terms
    assert X[1, 10:13].tolist() == [0, 1, 0] and X[1, 13:16].tolist() == [0, 1, 0]


def test_newton_recovers_known_model():
    rng = np.random.default_rng(0)
    n, d = 20000, 4
    X = np.hstack([rng.normal(size=(n, d - 1)), np.ones((n, 1))])
    W_true = rng.normal(scale=1.0, size=(d, 5))
    P = L.softmax(np.hstack([np.zeros((n, 1)), X @ W_true]))
    y = np.array([rng.choice(6, p=p) for p in P])
    clf = L.SoftmaxClassifier().fit(X, y, l2=1e-6, steps=30)
    assert clf.grad_norm < 1e-6
    assert all(b <= a + 1e-12 for a, b in zip(clf.history, clf.history[1:]))   # objective never rises
    assert np.max(np.abs(clf.W - W_true)) < 0.15


def test_temperature_recovers_known_value():
    rng = np.random.default_rng(1)
    n = 30000
    X = np.hstack([rng.normal(size=(n, 2)), np.ones((n, 1))])
    W = rng.normal(scale=1.5, size=(3, 5))
    clf = L.SoftmaxClassifier(W, 1.0)
    P = clf.proba(X, T=1.6)
    y = np.array([rng.choice(6, p=p) for p in P])
    assert clf.fit_temperature(X, y) == pytest.approx(1.6, abs=0.08)
