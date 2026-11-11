"""Phase 3, Stage D: independent validation V1 to V9 (decision 39 thresholds).

    python -m sim.validation            all 30,000 test scenarios (about 5 to 10 minutes)
    python -m sim.validation 3000       a quicker look on the first 3,000

The method was fixed in the Phase 3 doc before any check was run:
- every policy plays the same test scenarios with the same pre-drawn coins
- point estimates decide pass or fail; standard errors are reported alongside
- money arrives on the decision day, except a scheduled retry, which debits the next day (V1)
- V5 judges only attempt numbers with at least 200 attempts
"""
import sys
import numpy as np

from .config import load
from .engine import run_episode
from .features import SOFT_CAUSES
from .generator import Generator
from .reward import RewardModel
from . import policies as P

HARD = ("expired_card", "suspected_fraud", "hard_other")
CADENCE = sorted(P.EMAIL_DAYS)            # Phase 0: days 0, 3, 7, 10, 13
MIN_ATTEMPTS = 200


def emails_first(k):
    days = set(CADENCE[:k])

    def policy(obs, rng):
        if obs["day"] in days and 3 in obs["allowed"]:
            return 3, 1.0
        return 8, 1.0
    return policy


def play(cfg, gen, rm, policy, seeds):
    """One row per episode: true cause, recovered, money arrival day, and each retry's outcome."""
    rows = []
    for s in seeds:
        ep = run_episode(cfg, gen, rm, s, policy)
        last = ep.history[-1]
        arrival = None
        if ep.recovered:
            arrival = last["day"] + (1 if last["arm"] == 2 else 0)
        retries = [r["recovered"] for r in ep.history if r["arm"] in (1, 2)]
        rows.append({"cause": ep.sc["true_cause"], "recovered": ep.recovered,
                     "arrival": arrival, "retries": retries})
    return rows


def rate(rows, cond=lambda r: True):
    x = np.array([r["recovered"] for r in rows if cond(r)], float)
    n = len(x)
    return (x.mean() if n else float("nan")), (x.std() / np.sqrt(n) if n else float("nan")), n


def verdict(ok):
    return "PASS" if ok else "FAIL"


def main(n=None):
    cfg = load("config/simulator.yaml")
    gen, rm = Generator(cfg), RewardModel(cfg)
    ts = cfg["seeds"]["test_set"]
    n = n or ts["count"]
    seeds = range(ts["start"], ts["start"] + n)
    print(f"Phase 3 Stage D: independent validation on {n:,} test scenarios\n")

    runs = {}
    plan = [("no_action", P.no_action), ("retries_only", P.retries_only),
            ("always_retry_immediately", P.always_retry_immediately),
            ("full_stack_rules", P.full_stack_rules)] + \
           [(f"emails_first_{k}", emails_first(k)) for k in range(1, 6)]
    for name, pol in plan:
        print(f"  playing {name} ...", flush=True)
        runs[name] = play(cfg, gen, rm, pol, seeds)
    print()
    res = {}

    # V1 recovery timing under full stack rules
    fs = runs["full_stack_rules"]
    arr = np.array([r["arrival"] for r in fs if r["recovered"]])
    v1 = (arr <= 10).mean()
    res["V1"] = verdict(0.85 <= v1 <= 0.95)
    print("V1 Share of recoveries within 10 days, full stack rules")
    print(f"  {v1:.3f} of {len(arr):,} recoveries (median day {np.median(arr):.0f}); band 0.85 to 0.95 "
          f"(Recurly about 90%)  ->  {res['V1']}\n")

    # V2 retries do not fix hard declines
    is_hard = lambda r: r["cause"] in HARD
    ro, na = runs["retries_only"], runs["no_action"]
    r_ro, se_ro, nh = rate(ro, is_hard)
    r_na, se_na, _ = rate(na, is_hard)
    v2 = r_ro - r_na
    res["V2"] = verdict(v2 <= 0.05)
    print("V2 Retries only minus no action, true hard declines (same customers)")
    print(f"  retries only {r_ro:.3f} (se {se_ro:.3f}), no action {r_na:.3f} (se {se_na:.3f}), n {nh:,}; "
          f"difference {v2 * 100:+.1f} points, limit +5  ->  {res['V2']}\n")

    # V3 cause order under retries only
    by = {c: rate(ro, lambda r, c=c: r["cause"] == c) for c in
          ("insufficient_funds", "processing_error", "do_not_honor") + HARD}
    soft_min = min(by["insufficient_funds"][0], by["processing_error"][0])
    hard_max = max(by[c][0] for c in HARD)
    res["V3"] = verdict(soft_min > hard_max)
    print("V3 Recovery by true cause, retries only")
    for c, (m, se, k) in by.items():
        tag = " (reported only)" if c == "do_not_honor" else ""
        print(f"  {c:20s} {m:.3f} (se {se:.3f}, n {k:,}){tag}")
    print(f"  lowest main soft cause {soft_min:.3f} vs highest hard cause {hard_max:.3f}  ->  {res['V3']}\n")

    # V4 always retry immediately
    ar = runs["always_retry_immediately"]
    parts = {"all": lambda r: True, "insufficient_funds": lambda r: r["cause"] == "insufficient_funds",
             "processing_error": lambda r: r["cause"] == "processing_error"}
    a4 = {k: (rate(ar, f)[0], rate(ro, f)[0]) for k, f in parts.items()}
    ok4 = a4["all"][0] < a4["all"][1] and a4["insufficient_funds"][0] < a4["insufficient_funds"][1] \
        and a4["processing_error"][0] >= a4["processing_error"][1]
    res["V4"] = verdict(ok4)
    print("V4 Always retry immediately vs retries only (scheduled, about every 2 days)")
    for k, (a, b) in a4.items():
        need = "at or above" if k == "processing_error" else "below"
        print(f"  {k:20s} immediate {a:.3f} vs scheduled {b:.3f} (must be {need})")
    print(f"  ->  {res['V4']}\n")

    # V5 success by attempt number under retries only
    att, suc = {}, {}
    for r in ro:
        for k, ok in enumerate(r["retries"], start=1):
            att[k] = att.get(k, 0) + 1
            suc[k] = suc.get(k, 0) + int(ok)
    judged = [k for k in sorted(att) if att[k] >= MIN_ATTEMPTS]
    rates = {k: suc[k] / att[k] for k in judged}
    rises = [k for k in judged if k >= 3 and k - 1 in rates and rates[k] > rates[k - 1] + 0.01]
    res["V5"] = verdict(not rises)
    print("V5 Success rate of the k-th retry, retries only (judged where at least 200 attempts)")
    print("  " + ", ".join(f"{k}: {rates[k]:.3f} (n {att[k]:,})" for k in judged))
    first_retry = suc.get(1, 0) / n
    by3 = sum(suc.get(k, 0) for k in (1, 2, 3)) / n
    print(f"  share of all failed payments recovered by retry 1: {first_retry:.3f}; by retries 1 to 3: "
          f"{by3:.3f} (Recurly via dunningcompare: 24% and 35%, reported only)")
    print(f"  rises of more than 1 point from attempt 3 on: {rises if rises else 'none'}  ->  {res['V5']}\n")

    # V6 extra recovery from each email
    em = [rate(runs[f"emails_first_{k}"])[0] for k in range(1, 6)]
    gains = [em[k] - em[k - 1] for k in range(1, 5)]
    res["V6"] = verdict(all(0.005 <= g <= 0.03 for g in gains))
    print("V6 Extra recovery from emails 2 to 5 of the Phase 0 cadence")
    print("  recovery with 1 to 5 emails: " + ", ".join(f"{x:.3f}" for x in em))
    print("  extra from email 2 to 5: " + ", ".join(f"{g * 100:+.1f}" for g in gains)
          + " points; band +0.5 to +3.0 (Churnkey +1 to 2)  ->  " + res["V6"] + "\n")

    # V7, V8 totals
    r_fs = rate(fs)[0]
    r_ro_all = rate(ro)[0]
    res["V7"] = verdict(r_ro_all <= 0.476 <= r_fs)
    res["V8"] = verdict(abs(r_fs - 0.70) <= 0.05)
    print("V7 Industry median 47.6% between retries only and full stack")
    print(f"  retries only {r_ro_all:.3f}, full stack {r_fs:.3f}  ->  {res['V7']}")
    print("V8 Full stack rules vs 70% plus or minus 5 (global card based figure; no India figure qualified)")
    print(f"  {r_fs:.3f}  ->  {res['V8']}\n")

    # V9 soft decline share
    soft = np.mean([r["cause"] in SOFT_CAUSES for r in na])
    res["V9"] = verdict(0.70 <= soft <= 0.90)
    print("V9 Soft decline share of true causes")
    print(f"  {soft:.3f}; band 0.70 to 0.90 (Phase 1, Solidgate); Checkout.com 0.80 to 0.90 reported  ->  {res['V9']}\n")

    print("Summary: " + ", ".join(f"{k} {v}" for k, v in res.items()))
    return res


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else None)
