"""Step 6: the binding run. All seven Phase 1 checks on situations that real episodes reach.

    python -m sim.binding [episodes]

Binding situations: every day of episodes played by the uniform random logging policy (the
policy that will generate the warm start history), fixed before running (decision 32).
Situations reached by the oracle and by the warm start logging mix (decision 33) are reported
alongside but do not decide pass or fail.
"""
import sys
import numpy as np

from .config import load
from .engine import run_episode
from .features import ALL
from .generator import Generator, history_features
from .reward import RewardModel, ARMS
from . import policies as P
from .checks import tricky_cases

HIST = ["engagement_score", "past_email_open_rate", "prior_failures_90d",
        "historical_recovery_rate", "prior_cancellation_count"]


def collect(cfg, gen, rm, policy, start, n):
    rows = []
    for s in range(start, start + n):
        ep = run_episode(cfg, gen, rm, s, policy)
        for r in ep.history:
            rows.append((ep, r))
    return rows


def best_arm(rewards):
    top = max(rewards.values())
    tied = [a for a, v in rewards.items() if v >= top - 1e-9]
    return 8 if 8 in tied else min(tied)


def analyse(cfg, rm, rows):
    c = cfg["checks"]
    n = len(rows)
    feats = [dict(zip(ALL, r["x"])) for _, r in rows]
    best = {a: 0 for a in ARMS}
    cap_hits = cap_total = close = 0
    X, R = np.array([r["x"] for _, r in rows]), np.zeros((n, 8))
    for i, ((ep, r), f) in enumerate(zip(rows, feats)):
        rew = {}
        for a in ARMS:
            R[i, a - 1] = rm.expected_reward(f, a, r["belief"])     # belief updated along the episode
            if a in r["allowed"]:
                rew[a] = R[i, a - 1]
                raw = rm.raw_by_cause(f, a)[ep.cause_i]            # true cause, ordinary customer
                cap_total += 1
                cap_hits += int(raw < rm.cap_lo or raw > rm.cap_hi)
        best[best_arm(rew)] += 1
        v = sorted(rew.values(), reverse=True)
        close += int(len(v) > 1 and v[0] - v[1] <= c["close_call_max_gap"])
    shares = {a: best[a] / n for a in ARMS}

    # straight line fit per arm (what LinUCB converges to), overall and on last days
    last = X[:, ALL.index("days_to_access_cutoff")] == 1
    fit = {}
    P_hat = np.zeros_like(R)
    for j, a in enumerate(ARMS):
        w = np.linalg.lstsq(X, R[:, j], rcond=None)[0]
        P_hat[:, j] = X @ w
        res = R[:, j] - P_hat[:, j]
        fit[a] = (1 - res.var() / R[:, j].var(), np.abs(res).mean(),
                  np.abs(res[last]).mean() if last.any() else float("nan"))
    wrong = lost = 0.0
    for i, (_, r) in enumerate(rows):
        idx = [a - 1 for a in r["allowed"]]
        t, p = idx[int(np.argmax(R[i, idx]))], idx[int(np.argmax(P_hat[i, idx]))]
        wrong += t != p
        lost += R[i, t] - R[i, p]
    best_mean = float(np.mean([R[i, [a - 1 for a in r["allowed"]]].max() for i, (_, r) in enumerate(rows)]))

    # decision 16 audit on reached situations: recorded history features equal a fresh
    # computation from events strictly before that day
    rng = np.random.default_rng(0)
    bad = 0
    sample = rng.choice(n, size=min(2000, n), replace=False)
    for i in sample:
        ep, r = rows[i]
        h = history_features(ep.sc["log"], as_of=r["day"], open_prior=ep.sc["open_prior"])
        f = feats[i]
        bad += any(abs(f[k] - h[k]) > 1e-12 for k in HIST)
    return {"n": n, "shares": shares, "cap": cap_hits / cap_total, "close_share": close / n,
            "fit": fit, "last_share": last.mean(), "wrong": wrong / n, "lost": lost / n,
            "best_mean": best_mean, "history_bad": bad, "history_checked": len(sample)}


def show(title, a, cfg):
    c = cfg["checks"]
    print(f"\n{title}: {a['n']} situations")
    for arm, s in a["shares"].items():
        flag = "DEAD" if s < c["dead_arm_min_share"] else "DOMINANT" if s > c["dominant_arm_max_share"] else "ok"
        print(f"  {arm} {ARMS[arm]:30s} {s:6.3f}  {flag}")
    print(f"  cap rate {a['cap']:.3f}  {'PASS' if a['cap'] < c['cap_rate_max'] else 'FAIL'} (max {c['cap_rate_max']})")
    print(f"  last day situations {a['last_share']:.3f}; straight line mean miss on last days, per arm: "
          + ", ".join(f"{k}:{v[2]:.3f}" for k, v in a["fit"].items()))
    print(f"  R2 per arm: " + ", ".join(f"{k}:{v[0]:.3f}" for k, v in a["fit"].items()))
    print(f"  best straight line picks a worse arm {a['wrong']:.3f} of the time, losing {a['lost']:.4f} bills "
          f"per decision ({a['lost'] / a['best_mean']:.1%} of the average best reward {a['best_mean']:.3f})")
    print(f"  natural close calls (top two within {c['close_call_max_gap']}): {a['close_share']:.3f} of situations")
    print(f"  history features recomputed from past events only: {a['history_checked'] - a['history_bad']}"
          f"/{a['history_checked']} match  {'PASS' if a['history_bad'] == 0 else 'FAIL'}")


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 5000
    cfg = load("config/simulator.yaml")
    gen, rm = Generator(cfg), RewardModel(cfg)
    start = cfg["seeds"]["small_batch"]["start"]
    show("BINDING: situations reached by the random logging policy",
         analyse(cfg, rm, collect(cfg, gen, rm, P.uniform_random, start, n)), cfg)
    show("Third view (information only): situations reached by the warm start logging mix",
         analyse(cfg, rm, collect(cfg, gen, rm, P.logging_mix, start, n)), cfg)
    show("Second view: situations reached by the oracle",
         analyse(cfg, rm, collect(cfg, gen, rm, P.make_oracle(rm), start, n)), cfg)
    print("\nTricky cases (constructed, decision 14):")
    for name, d in tricky_cases(cfg, gen, rm).items():
        print(f"  {name}: gap {d['gap']:.3f} {'CLOSE CALL' if d['close_call'] else 'NOT CLOSE'}; top 2 {d['top'][:2]}")
    print("\nPublished totals: run  python -m sim.calibrate --report")
