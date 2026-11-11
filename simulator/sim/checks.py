"""Step 3 provisional checks on sampled situations (decision 18 thresholds).

Run from the simulator folder:  python -m sim.checks  [number_of_scenarios]

Situations here are SAMPLED, not reached by real episodes: each step 2 scenario is moved
to a random day of its cycle with plausible counters. Results are provisional; the binding
run is step 6, on situations that episodes actually reach. A sampled situation has no record of
which attempts failed, so its answer key uses the day 0 belief (calibrated q x type shares);
the binding run uses the belief updated along the real episode (decision 45).
"""
import sys
import numpy as np

from .config import load
from .features import ALL, add_helpers
from .generator import Generator, history_features, MONTH_DAYS
from .masks import allowed_arms
from .reward import ARMS, RewardModel


def sample_situation(sc, rng, cutoff):
    f = dict(sc["features"])
    t = int(rng.integers(0, cutoff))
    grace = t > 3 and rng.random() < 0.2
    f["days_since_first_failure"] = t
    f["days_to_access_cutoff"] = cutoff - t + (7 if grace else 0)
    f["attempt_number"] = int(min(rng.binomial(t + 1, 0.4), 8))
    f["days_since_last_attempt"] = 0 if t == 0 else int(rng.integers(0, min(t, 4) + 1))
    day = (sc["day_of_month"] + t - 1) % MONTH_DAYS + 1
    f["days_to_next_payday"] = 0 if (day == MONTH_DAYS or day <= 7) else MONTH_DAYS - day
    h = history_features(sc["log"], as_of=t, open_prior=sc["open_prior"])
    for k in ("engagement_score", "past_email_open_rate", "prior_failures_90d",
              "historical_recovery_rate", "prior_cancellation_count"):
        f[k] = h[k]
    f["emails_sent_7d"] = int(min(rng.binomial(min(t, 7) + 1, 0.3), 3))
    add_helpers(f, sc["bill"])
    state = {"grace_used": int(grace), "discount_used_12m": int(rng.random() < 0.1),
             "prompts_sent": int(rng.choice(3, p=[0.7, 0.2, 0.1])),
             "escalations": int(rng.random() < 0.1), "debit_pending": bool(rng.random() < 0.15),
             "method": sc["method"], "retries_today": 0}
    return f, state


def run(cfg, n=4000, seed=2026):
    gen, rm = Generator(cfg), RewardModel(cfg)
    rng = np.random.default_rng(seed)
    cutoff = cfg["episode"]["access_cutoff_days"]["value"]
    start = cfg["seeds"]["small_batch"]["start"]
    best_counts = {a: 0 for a in ARMS}
    cap_hits = cap_total = 0
    X = {a: [] for a in ARMS}
    Y = {a: [] for a in ARMS}
    tags = {a: [] for a in ARMS}
    allowed_log = []
    for i in range(n):
        sc = gen.scenario(start + i)
        f, state = sample_situation(sc, rng, cutoff)
        allowed, _ = allowed_arms(f, state, cfg)
        allowed_log.append(allowed)
        rewards = {}
        belief = rm.prior(sc["q"])
        for a in ARMS:
            r = rm.expected_reward(f, a, belief)
            raw = rm.raw_by_cause(f, a)[sc["cause_idx"]]     # true cause, ordinary customer
            X[a].append([f[k] for k in ALL])
            Y[a].append(r)
            tags[a].append((f["days_to_access_cutoff"] == 1, f["billing_annual"] == 1.0))
            if a in allowed:
                rewards[a] = r
                cap_total += 1
                cap_hits += int(raw < rm.cap_lo or raw > rm.cap_hi)
        # ties (grace equals no action except near cutoff) go to the simpler arm: no action,
        # then the lowest cost arm, so an arm never gets credit for an exact tie
        top = max(rewards.values())
        tied = [a for a, r in rewards.items() if r >= top - 1e-9]
        best = 8 if 8 in tied else min(tied, key=lambda a: (rm.cost.get(a, 0), a))
        best_counts[best] += 1

    shares = {a: best_counts[a] / n for a in ARMS}
    # decision cost of the cap and other bends: fit the best straight line per arm to the true
    # rewards (what LinUCB converges to) and count how often it picks a worse arm
    Xs = np.array(X[1]); R = np.column_stack([np.array(Y[a]) for a in ARMS])
    W = [np.linalg.lstsq(Xs, R[:, j], rcond=None)[0] for j in range(8)]
    P = np.column_stack([Xs @ w for w in W])
    wrong = lost = 0.0
    for i, al in enumerate(allowed_log):
        idx = [a - 1 for a in al]
        t, p = idx[int(np.argmax(R[i, idx]))], idx[int(np.argmax(P[i, idx]))]
        wrong += t != p
        lost += R[i, t] - R[i, p]
    line_cost = {"wrong_arm_share": wrong / n, "reward_lost": lost / n,
                 "mean_best_reward": float(np.mean([R[i, [a - 1 for a in al]].max() for i, al in enumerate(allowed_log)]))}
    lin = {}
    for a in ARMS:
        Xa, ya = np.array(X[a]), np.array(Y[a])
        coef, *_ = np.linalg.lstsq(Xa, ya, rcond=None)
        res = ya - Xa @ coef
        t = np.array(tags[a])
        lin[a] = {"r2": 1 - res.var() / ya.var(),
                  "mae_all": np.abs(res).mean(),
                  "mae_last_day": np.abs(res[t[:, 0]]).mean() if t[:, 0].any() else float("nan"),
                  "mae_annual": np.abs(res[t[:, 1]]).mean()}
    return shares, cap_hits / cap_total, lin, tricky_cases(cfg, gen, rm), line_cost


def tricky_cases(cfg, gen, rm):
    """Decision 14: the three cases where the best action should not be obvious."""
    base = gen.scenario(cfg["seeds"]["small_batch"]["start"])
    cutoff = cfg["episode"]["access_cutoff_days"]["value"]

    def make(probs, **over):
        # fixed customer so the cases do not drift when the population changes:
        # monthly Rs 499 plan, median remaining months, average engagement and open rate
        f = dict(base["features"])
        f.update(expected_remaining_months=6.8, billing_annual=0.0, is_entry_plan=0.0,
                 amount_log=np.log(499), engagement_score=0.5, past_email_open_rate=0.2584,
                 prior_failures_90d=0, historical_recovery_rate=0.5, prior_cancellation_count=0,
                 emails_sent_7d=0, pm_upi_autopay=1.0, pm_enach=0.0)
        over.setdefault("_bill", 499)
        for c, p in zip(["insufficient_funds", "expired_card", "do_not_honor",
                         "processing_error", "suspected_fraud", "hard_other"], probs):
            f[f"p_{c}"] = p
        f.update(over)
        bill = over.pop("_bill", base["bill"]) if "_bill" in over else base["bill"]
        f.pop("_bill", None)
        add_helpers(f, bill)
        return f

    cases = {
        "1 do not honor, mid size bill (card, Rs 499)": make(
            [0.10, 0.05, 0.70, 0.10, 0.02, 0.03], pm_upi_autopay=0.0, pm_enach=0.0,
            amount_log=np.log(499), _bill=499, days_since_first_failure=3, days_to_access_cutoff=cutoff - 3,
            attempt_number=1, days_since_last_attempt=2),
        # probabilities given here are treated as a calibrated belief (Layer 2 calibrated)
        "2 insufficient funds, cutoff in 2 days, payday in 3": make(
            [0.85, 0.0, 0.0, 0.10, 0.01, 0.04], days_to_access_cutoff=2, days_to_next_payday=3,
            days_since_first_failure=cutoff - 2, attempt_number=2, days_since_last_attempt=2),
        "2b same, on the last day (cutoff in 1, payday in 2)": make(
            [0.85, 0.0, 0.0, 0.10, 0.01, 0.04], days_to_access_cutoff=1, days_to_next_payday=2,
            days_since_first_failure=cutoff - 1, attempt_number=2, days_since_last_attempt=2),
        "3 expired card, rarely opens email": make(
            [0.05, 0.80, 0.05, 0.05, 0.02, 0.03], pm_upi_autopay=0.0, pm_enach=0.0,
            past_email_open_rate=0.08, days_since_first_failure=1, days_to_access_cutoff=cutoff - 1),
    }
    gap = cfg["checks"]["close_call_max_gap"]
    out = {}
    for name, f in cases.items():
        r = sorted(((rm.expected_reward(f, a), a) for a in ARMS), reverse=True)
        out[name] = {"top": [(ARMS[a], round(v, 3)) for v, a in r[:3]],
                     "gap": r[0][0] - r[1][0], "close_call": r[0][0] - r[1][0] <= gap}
    return out


def report(cfg, n):
    shares, cap_rate, lin, tricky, line_cost = run(cfg, n)
    c = cfg["checks"]
    print(f"Sampled situations: {n}\n")
    print("Share of situations where each arm is truly best (allowed arms only):")
    for a, s in shares.items():
        flag = "DEAD" if s < c["dead_arm_min_share"] else "DOMINANT" if s > c["dominant_arm_max_share"] else "ok"
        print(f"  {a} {ARMS[a]:30s} {s:6.3f}  {flag}")
    print(f"\nCap rate (allowed arm decisions hitting 1% or 99%): {cap_rate:.3f}  "
          f"{'ok' if cap_rate < c['cap_rate_max'] else 'FAIL'} (max {c['cap_rate_max']})")
    print("\nStraight line fit of expected reward on the 29 features, per arm:")
    print(f"  {'arm':32s} {'R2':>6s} {'mean miss':>10s} {'last day':>10s} {'annual':>8s}")
    for a, d in lin.items():
        print(f"  {a} {ARMS[a]:30s} {d['r2']:6.3f} {d['mae_all']:10.4f} {d['mae_last_day']:10.4f} {d['mae_annual']:8.4f}")
    print(f"\nBest straight line per arm picks a worse arm in {line_cost['wrong_arm_share']:.3f} of situations, "
          f"losing {line_cost['reward_lost']:.4f} bills per decision (best arm averages {line_cost['mean_best_reward']:.3f})")
    print(f"\nTricky cases (close call if top two within {c['close_call_max_gap']} bills):")
    for name, d in tricky.items():
        print(f"  {name}: gap {d['gap']:.3f} {'CLOSE CALL' if d['close_call'] else 'NOT CLOSE'}; top 3 {d['top']}")


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 4000
    report(load("config/simulator.yaml"), n)
