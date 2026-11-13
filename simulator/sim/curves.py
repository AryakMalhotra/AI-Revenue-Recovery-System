"""Phase 4: learning curve (training regret) report, promised in the evaluation plan.

    python -m sim.curves        reads data/generated/compare_results.npz, prints the table,
                                saves data/generated/curves_summary.json

compare_results.npz holds {kind}__{seed}__curve for 5 learners x 20 run seeds: 20 points, each the
mean answer key regret per decision against the myopic oracle over one twentieth of the
200,000 training episodes (sim.methods.train). Regret is in bills per decision (reward per rupee
owed). Lower is better; 0 means every decision matched the myopic oracle's expected reward.
Report only: no pass or fail threshold is attached (decision 54 judges the frozen test set).
"""
import json
import os
import numpy as np

KINDS = ["linucb", "collapsed", "greedy", "egreedy", "thompson"]
SEEDS = list(range(100, 120))
OUT = os.path.join("data", "generated")


def summarise(d):
    res = {}
    for k in KINDS:
        C = np.stack([d[f"{k}__{s}__curve"] for s in SEEDS]).astype(float)   # 20 seeds x 20 chunks
        mean, sd = C.mean(axis=0), C.std(axis=0, ddof=1)
        lo, hi = np.percentile(C, 10, axis=0), np.percentile(C, 90, axis=0)
        first, last4 = C[:, 0], C[:, -4:].mean(axis=1)                       # per seed
        res[k] = {"mean": mean.round(5).tolist(), "sd": sd.round(5).tolist(),
                  "p10": lo.round(5).tolist(), "p90": hi.round(5).tolist(),
                  "first": float(first.mean()), "last_fifth": float(last4.mean()),
                  "last_fifth_sd": float(last4.std(ddof=1)),
                  "drop": float(1 - last4.mean() / first.mean()),
                  "whole_run": float(C.mean())}
    return res


def main():
    d = np.load(os.path.join(OUT, "compare_results.npz"))
    res = summarise(d)
    print("Learning curves: mean answer key regret per decision against the myopic oracle (bills),")
    print("20 points per run (one per 10,000 training episodes), 20 run seeds\n")
    print(f"  {'learner':10s} {'first':>8s} {'last fifth':>11s} {'(sd seeds)':>11s} {'drop':>6s} {'whole run':>10s}")
    for k in sorted(KINDS, key=lambda k: res[k]["last_fifth"]):
        r = res[k]
        print(f"  {k:10s} {r['first']:8.4f} {r['last_fifth']:11.4f} {r['last_fifth_sd']:11.4f} "
              f"{r['drop']:6.1%} {r['whole_run']:10.4f}")
    print("\nMean curve per learner (chunks 1 to 20)")
    for k in KINDS:
        print(f"  {k:10s} " + " ".join(f"{v:.4f}" for v in res[k]["mean"]))
    with open(os.path.join(OUT, "curves_summary.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(f"\nSaved {os.path.join(OUT, 'curves_summary.json')}")


if __name__ == "__main__":
    main()
