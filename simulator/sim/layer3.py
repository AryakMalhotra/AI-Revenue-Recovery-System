"""Phase 4, Layer 3: the warm start reward model (decision 55).

One ridge regression line per action, predicting reward from the 29 features (standardised, plus an
intercept), fitted on the logged history. Used three ways:
  - warm start for LinUCB and the other learners (its sufficient statistics)
  - the greedy ablation D2 (best predicted allowed action, no exploration)
  - the outcome model for doubly robust off-policy evaluation

Only what a real system would observe is read from the log: features x, action, pick probability,
reward actually paid, and the allowed set. The simulator's answer key columns (expected_reward,
chance) are never read (OBSERVABLE below is enforced).

    python -m sim.layer3          fit both candidates, choose by the decision 55 rule, save layer3.npz
"""
import os
import sys
import time
import numpy as np

from .config import load
from .engine import run_episode
from .generator import Generator
from .reward import RewardModel
from . import policies as P

OBSERVABLE = ("seed", "day", "arm", "propensity", "reward", "x", "allowed")
LOG = os.path.join("data", "generated", "logged_history.npz")
OUT = os.path.join("data", "generated", "layer3.npz")
LAM = 1.0
CLIP = 10.0
N_ARMS = 8


def load_logged(path=LOG):
    """The logged history, observable columns only."""
    d = np.load(path)
    return {k: d[k] for k in OBSERVABLE}


class Scaler:
    """Standardise the 29 features with the logged history's statistics and append an intercept."""

    def __init__(self, mu, sd):
        self.mu, self.sd = np.asarray(mu, float), np.asarray(sd, float)

    @classmethod
    def fit(cls, x):
        mu, sd = x.mean(axis=0), x.std(axis=0)
        sd = np.where(sd > 1e-12, sd, 1.0)            # constant features are left unscaled
        return cls(mu, sd)

    def __call__(self, x):
        x = np.atleast_2d(np.asarray(x, float))
        z = (x - self.mu) / self.sd
        return np.hstack([z, np.ones((len(z), 1))])


def sufficient_stats(z, arm, r, w=None):
    """Per action: A = sum w z z', b = sum w r z, n = count (actions numbered 1 to 8)."""
    d = z.shape[1]
    A, b, n = np.zeros((N_ARMS, d, d)), np.zeros((N_ARMS, d)), np.zeros(N_ARMS, int)
    w = np.ones(len(r)) if w is None else w
    for a in range(1, N_ARMS + 1):
        m = arm == a
        zw = z[m] * w[m, None]
        A[a - 1] = zw.T @ z[m]
        b[a - 1] = zw.T @ r[m]
        n[a - 1] = m.sum()
    return A, b, n


def ridge(A, b, lam=LAM):
    d = A.shape[1]
    return np.stack([np.linalg.solve(A[i] + lam * np.eye(d), b[i]) for i in range(len(A))])


def ips_weights(arm, prop, clip=CLIP):
    """1 / pick probability, clipped, renormalised to mean 1 within each action."""
    w = np.minimum(1.0 / prop, clip)
    for a in range(1, N_ARMS + 1):
        m = arm == a
        if m.any():
            w[m] /= w[m].mean()
    return w


class Layer3:
    def __init__(self, scaler, theta):
        self.scaler, self.theta = scaler, theta

    def predict(self, x):
        """Predicted reward of each of the 8 actions (array, action 1 first)."""
        return self.scaler(x) @ self.theta.T

    def greedy(self):
        """Policy: the allowed action with the highest predicted reward (ties: lowest number)."""
        def policy(obs, rng):
            p = self.predict(obs["x"])[0]
            return max(obs["allowed"], key=lambda a: (p[a - 1], -a)), 1.0
        return policy

    @classmethod
    def load(cls, path=OUT):
        d = np.load(path)
        return cls(Scaler(d["mu"], d["sd"]), d["theta"])


def fit_variant(log, weighted, rows=None):
    rows = np.arange(len(log["arm"])) if rows is None else rows
    x, arm, r = log["x"][rows].astype(float), log["arm"][rows], log["reward"][rows]
    scaler = Scaler.fit(x)
    z = scaler(x)
    w = ips_weights(arm, log["propensity"][rows]) if weighted else None
    A, b, n = sufficient_stats(z, arm, r, w)
    return Layer3(scaler, ridge(A, b)), (A, b, n)


def holdout_r2(model, log, rows):
    z_pred = model.predict(log["x"][rows])
    arm, r = log["arm"][rows], log["reward"][rows]
    out = []
    for a in range(1, N_ARMS + 1):
        m = arm == a
        resid = r[m] - z_pred[m, a - 1]
        out.append(1 - resid.var() / r[m].var() if m.sum() > 1 and r[m].var() > 0 else float("nan"))
    return out


def play_policy(cfg, gen, rm, policy, seeds):
    tot, rec, key_gap = [], [], []
    for s in seeds:
        ep = run_episode(cfg, gen, rm, s, policy)
        tot.append(sum(r["reward"] for r in ep.history))
        rec.append(ep.recovered)
    return np.array(tot), float(np.mean(rec))


def key_gap(cfg, gen, rm, model, seeds):
    """Mean absolute gap between Layer 3's prediction and the simulator's answer key, over the
    situations the myopic oracle reaches (allowed actions only), in bills."""
    gaps = []
    oracle = P.make_oracle(rm)
    from .engine import Episode
    for s in seeds:
        ep = Episode(cfg, gen, rm, s)
        while not ep.done:
            obs = ep.observe()
            pred = model.predict(obs["x"])[0]
            for a in obs["allowed"]:
                gaps.append(abs(pred[a - 1] - rm.expected_reward(obs["features"], a, obs["belief"])))
            ep.step(oracle(obs, None)[0])
    return float(np.mean(gaps))


def main(n_val=3000):
    t0 = time.time()
    cfg = load("config/simulator.yaml")
    gen, rm = Generator(cfg), RewardModel(cfg)
    log = load_logged()
    seeds_log = np.unique(log["seed"])
    cut = seeds_log[int(len(seeds_log) * 0.9)]
    train_rows, hold_rows = np.where(log["seed"] < cut)[0], np.where(log["seed"] >= cut)[0]
    print(f"Phase 4 Layer 3 (decision 55): {len(log['arm']):,} logged decisions, "
          f"actions 1 to 8: {np.bincount(log['arm'], minlength=9)[1:].tolist()}\n")

    val = cfg["seeds"]["validation"]
    seeds = range(val["start"], val["start"] + n_val)
    res = {}
    for name, weighted in (("A_unweighted", False), ("B_ips_weighted", True)):
        m_tr, _ = fit_variant(log, weighted, train_rows)
        r2 = holdout_r2(m_tr, log, hold_rows)
        model, stats = fit_variant(log, weighted)            # final fit on all logged decisions
        tot, rec = play_policy(cfg, gen, rm, model.greedy(), seeds)
        gap = key_gap(cfg, gen, rm, model, list(seeds)[:300])
        res[name] = {"model": model, "stats": stats, "tot": tot, "rec": rec, "r2": r2, "gap": gap}
        print(f"{name}: held out R2 per action " + " ".join(f"{v:.2f}" for v in r2))
        print(f"  greedy on {n_val:,} validation scenarios: mean reward {tot.mean():.3f}, recovered {rec:.3f}; "
              f"mean gap to the answer key {gap:.3f} bills (oracle reached situations, 300 scenarios)\n")

    refs = {}
    for name, pol in (("full_stack_rules", P.full_stack_rules), ("myopic_oracle", P.make_oracle(rm)),
                      ("uniform_random", P.uniform_random)):
        tot, rec = play_policy(cfg, gen, rm, pol, seeds)
        refs[name] = tot
        print(f"Reference {name}: mean reward {tot.mean():.3f}, recovered {rec:.3f}")

    d = res["B_ips_weighted"]["tot"] - res["A_unweighted"]["tot"]
    se = d.std() / np.sqrt(len(d))
    choice = "B_ips_weighted" if d.mean() > 2 * se else "A_unweighted"
    print(f"\nB minus A: {d.mean():+.3f} (se {se:.3f}); rule: B only if ahead by more than 2 SE  ->  chosen {choice}")
    for name, tot in refs.items():
        dd = res[choice]["tot"] - tot
        print(f"  Layer 3 greedy minus {name}: {dd.mean():+.3f} (se {dd.std() / np.sqrt(len(dd)):.3f})")

    ch = res[choice]
    A, b, n = ch["stats"]
    np.savez(OUT, mu=ch["model"].scaler.mu, sd=ch["model"].scaler.sd, theta=ch["model"].theta,
             A=A, b=b, n=n, lam=LAM, variant=choice, weighted=(choice == "B_ips_weighted"))
    print(f"\nSaved {OUT} ({choice}); {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 3000)
