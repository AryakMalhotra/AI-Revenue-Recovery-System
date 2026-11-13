"""Phase 4, step 2: the learners on one shared linear core (decision 56).

Every learner keeps, for each of the 8 actions, a ridge model A, A inverse, b and theta = A inverse b
over standardised features plus an intercept, warm started at full trust from the logged history
(A = I + sum z z', b = sum r z). They differ only in how they score the allowed actions:

    linucb      theta'z + alpha x width            width = sqrt(z' A^-1 z)
    collapsed   the same, on 22 features (no Layer 2 cause probabilities, no p_soft_x_months)
    egreedy     theta'z; with probability epsilon a uniformly random allowed action
    thompson    theta'z + v x width x N(0, 1)      an exact draw of theta'z under N(theta, v^2 A^-1)
    greedy      theta'z, learning online, never exploring

Learners update only with the reward actually paid. Ties go to the lowest action number.
"""
import numpy as np

from .features import ALL
from .layer3 import Scaler, sufficient_stats, load_logged, LAM

N_ARMS = 8
COLLAPSED_DROP = [f"p_{c}" for c in ("insufficient_funds", "expired_card", "do_not_honor",
                                     "processing_error", "suspected_fraud", "hard_other")] + ["p_soft_x_months"]
FEATURES = {
    "full": list(range(len(ALL))),
    "collapsed": [i for i, n in enumerate(ALL) if n not in COLLAPSED_DROP],
}
KINDS = {"linucb": "full", "collapsed": "full", "egreedy": "full", "thompson": "full", "greedy": "full"}
KINDS["collapsed"] = "collapsed"
REFRESH = 10_000          # exact re-inversion after this many updates per action (numerical hygiene)


def warm_start(feature_set, log=None):
    """Scaler and full trust warm start statistics for a feature set, from the logged history."""
    log = load_logged() if log is None else log
    idx = FEATURES[feature_set]
    x = log["x"][:, idx].astype(float)
    scaler = Scaler.fit(x)
    A, b, n = sufficient_stats(scaler(x), log["arm"], log["reward"])
    return {"idx": np.array(idx), "mu": scaler.mu, "sd": scaler.sd, "A": A, "b": b, "n": n}


class LinearCore:
    def __init__(self, ws, lam=LAM):
        self.idx = ws["idx"]
        self.scaler = Scaler(ws["mu"], ws["sd"])
        d = ws["A"].shape[1]
        self.A = ws["A"] + lam * np.eye(d)[None]
        self.b = ws["b"].copy()
        self.Ainv = np.linalg.inv(self.A)
        self.theta = np.einsum("aij,aj->ai", self.Ainv, self.b)
        self.updates = np.zeros(N_ARMS, int)

    def z(self, x):
        return self.scaler(np.asarray(x, float)[self.idx])[0]

    def mean_width(self, z):
        mean = self.theta @ z
        width = np.sqrt(np.maximum(np.einsum("j,ajk,k->a", z, self.Ainv, z), 0.0))
        return mean, width

    def update(self, arm, z, r):
        i = arm - 1
        self.A[i] += np.outer(z, z)
        self.b[i] += r * z
        self.updates[i] += 1
        if self.updates[i] % REFRESH == 0:
            self.Ainv[i] = np.linalg.inv(self.A[i])
        else:
            u = self.Ainv[i] @ z
            self.Ainv[i] -= np.outer(u, u) / (1.0 + z @ u)
        self.theta[i] = self.Ainv[i] @ self.b[i]


class Learner:
    def __init__(self, kind, param, ws, run_seed):
        assert kind in KINDS
        self.kind, self.param = kind, param
        self.core = LinearCore(ws)
        self.rng = np.random.default_rng([run_seed, 11])
        self.frozen = False

    def choose(self, x, allowed):
        z = self.core.z(x)
        mean, width = self.core.mean_width(z)
        k, p = self.kind, self.param
        if k in ("linucb", "collapsed"):
            score = mean + p * width
        elif k == "thompson":
            score = mean + p * width * self.rng.standard_normal(N_ARMS)
        elif k == "egreedy":
            if self.rng.random() < p:
                return int(allowed[self.rng.integers(len(allowed))]), z
            score = mean
        else:                                   # greedy
            score = mean
        return max(allowed, key=lambda a: (score[a - 1], -a)), z

    def update(self, arm, z, r):
        if not self.frozen:
            self.core.update(arm, z, r)

    def freeze(self):
        """For evaluation (decision 56): no more learning and no more exploration. Every learner
        then plays greedily on what it learned, so the test compares what each exploration
        strategy taught the model; the cost of exploring is measured by training regret."""
        self.frozen = True
        self.kind = "greedy"
