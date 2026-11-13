"""Phase 4 step 2 checks on the learners (decision 56)."""
import numpy as np

from sim.learners import LinearCore, Learner, FEATURES, COLLAPSED_DROP
from sim.features import ALL


def _ws(d=29, seed=0):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(500, d + 1))
    A = np.stack([z.T @ z for _ in range(8)])
    b = rng.normal(size=(8, d + 1))
    return {"idx": np.arange(d), "mu": np.zeros(d), "sd": np.ones(d), "A": A, "b": b, "n": np.full(8, 500)}


def test_sherman_morrison_matches_exact_inverse():
    core = LinearCore(_ws())
    rng = np.random.default_rng(1)
    for _ in range(300):
        core.update(int(rng.integers(1, 9)), rng.normal(size=30), float(rng.normal()))
    for i in range(8):
        assert np.allclose(core.Ainv[i], np.linalg.inv(core.A[i]), atol=1e-9)
        assert np.allclose(core.theta[i], np.linalg.solve(core.A[i], core.b[i]), atol=1e-9)


def test_collapsed_drops_exactly_the_layer2_features():
    kept = [ALL[i] for i in FEATURES["collapsed"]]
    assert len(kept) == 22 and not set(kept) & set(COLLAPSED_DROP)


def test_learners_only_choose_allowed_and_are_reproducible():
    x = np.random.default_rng(2).normal(size=29)
    for kind, p in (("linucb", 0.5), ("thompson", 0.5), ("egreedy", 0.5), ("greedy", None)):
        a1 = [Learner(kind, p, _ws(), 100).choose(x, [2, 5, 8])[0] for _ in range(3)]
        assert all(a in (2, 5, 8) for a in a1)
        l1, l2 = Learner(kind, p, _ws(), 100), Learner(kind, p, _ws(), 100)
        assert [l1.choose(x, [1, 3, 4])[0] for _ in range(20)] == [l2.choose(x, [1, 3, 4])[0] for _ in range(20)]


def test_freeze_stops_learning_and_exploring():
    lr = Learner("egreedy", 1.0, _ws(), 100)          # always explores while learning
    lr.freeze()
    x = np.zeros(29)
    picks = {lr.choose(x, [1, 2, 3, 4])[0] for _ in range(50)}
    assert len(picks) == 1                            # greedy, deterministic
    before = lr.core.theta.copy()
    lr.update(1, np.ones(30), 5.0)
    assert np.array_equal(before, lr.core.theta)


def test_thompson_scalar_draw_matches_posterior():
    """theta'z + v*width*N(0,1) has the same distribution as z'theta~ with theta~ ~ N(theta, v^2 A^-1)."""
    core = LinearCore(_ws())
    z = np.random.default_rng(3).normal(size=30)
    rng = np.random.default_rng(4)
    th = rng.multivariate_normal(core.theta[0], 0.25 * core.Ainv[0], size=40000) @ z
    mean, width = core.mean_width(z)
    assert abs(th.mean() - mean[0]) < 4 * th.std() / 200 and abs(th.std() - 0.5 * width[0]) / (0.5 * width[0]) < 0.03
