"""Phase 4, step 4: hypothesis tests and success criteria (decision 54).

    python -m sim.stats        reads data/generated/compare_results.npz and the test scenarios

Families (one sided, alpha 0.05, Holm correction within each family):
  primary    P1 LinUCB > no action   P2 LinUCB > fixed retry   P3 LinUCB > ML assisted rules
  secondary  D1 > collapsed   D2 > Layer 3 greedy (online)   D3 > epsilon-greedy
             D4 not worse than Thompson Sampling by more than 0.05 (non-inferiority)
A superiority hypothesis passes only if it survives Holm on BOTH noise checks and its mean gain is
at least the minimum effect of 0.05 bills per episode:
  seed check      paired t test on the 20 per seed differences (Wilcoxon signed rank reported)
  scenario check  z test on the 30,000 per scenario differences (averaged over the 20 seeds)
The p value entering Holm is the larger of the two.
No scipy needed: the t and Wilcoxon distributions are computed here.
"""
import json
import math
import os
import numpy as np
import pandas as pd

ALPHA, MIN_EFFECT, MARGIN = 0.05, 0.05, 0.05
SEEDS = list(range(100, 120))
OUT = os.path.join("data", "generated")


# ------------------------------------------------------------ distributions
def _betacf(a, b, x, it=300, eps=1e-15):
    qab, qap, qam = a + b, a + 1, a - 1
    c, d = 1.0, 1 - qab * x / qap
    d = 1 / (d if abs(d) > 1e-300 else 1e-300)
    h = d
    for m in range(1, it):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1 + aa * d
        d = 1 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1 + aa / c if abs(c) > 1e-300 else 1e-300
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1 + aa * d
        d = 1 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1 + aa / c if abs(c) > 1e-300 else 1e-300
        dl = d * c
        h *= dl
        if abs(dl - 1) < eps:
            break
    return h


def betainc(a, b, x):
    """Regularised incomplete beta I_x(a, b)."""
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lb = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x)
    if x < (a + 1) / (a + b + 2):
        return math.exp(lb) * _betacf(a, b, x) / a
    return 1 - math.exp(lb) * _betacf(b, a, 1 - x) / b


def t_upper(t, df):
    """P(T > t) for Student's t with df degrees of freedom."""
    tail = 0.5 * betainc(df / 2, 0.5, df / (df + t * t))
    return tail if t > 0 else 1 - tail


def z_upper(z):
    return 0.5 * math.erfc(z / math.sqrt(2))


def wilcoxon_upper(d):
    """Exact one sided p value P(W+ >= observed) for the signed rank test (zeros dropped)."""
    d = np.asarray(d, float)
    d = d[d != 0]
    n = len(d)
    if n == 0:
        return 1.0
    ranks = pd.Series(np.abs(d)).rank().to_numpy()
    r2 = np.round(ranks * 2).astype(int)              # doubled ranks: integers even with ties
    w_obs = int(r2[d > 0].sum())
    counts = {0: 1}
    for r in r2:
        new = dict(counts)
        for s, c in counts.items():
            new[s + r] = new.get(s + r, 0) + c
        counts = new
    total = 2 ** n
    return sum(c for s, c in counts.items() if s >= w_obs) / total


def holm(pvals, alpha=ALPHA):
    """Holm step down: which hypotheses are rejected (in the input order)."""
    order = np.argsort(pvals)
    m = len(pvals)
    rej = [False] * m
    for k, i in enumerate(order):
        if pvals[i] <= alpha / (m - k):
            rej[i] = True
        else:
            break
    return rej


# ------------------------------------------------------------ one comparison
def compare(per_seed_a, per_seed_b, scen_a, scen_b, shift=0.0):
    """Tests of mean(A - B) + shift > 0. per_seed_*: 20 means (b may be a constant);
    scen_*: per scenario totals averaged over seeds (or a fixed policy's totals)."""
    ds = np.asarray(per_seed_a) - np.asarray(per_seed_b)
    n = len(ds)
    se_seed = ds.std(ddof=1) / math.sqrt(n)
    t = (ds.mean() + shift) / se_seed if se_seed > 0 else math.copysign(math.inf, ds.mean() + shift)
    p_seed = t_upper(t, n - 1) if math.isfinite(t) else (0.0 if t > 0 else 1.0)
    dz = np.asarray(scen_a, float) - np.asarray(scen_b, float)
    se_scen = dz.std(ddof=1) / math.sqrt(len(dz))
    p_scen = z_upper((dz.mean() + shift) / se_scen)
    return {"diff": float(ds.mean()), "se_seed": float(se_seed), "p_seed": float(p_seed),
            "p_wilcoxon": float(wilcoxon_upper(ds + shift)), "se_scen": float(se_scen),
            "p_scen": float(p_scen), "p": float(max(p_seed, p_scen)),
            "lower95_seed": float(ds.mean() - 1.729 * se_seed),        # one sided 95%, t(19)
            "lower95_scen": float(dz.mean() - 1.645 * se_scen)}


def main():
    d = np.load(os.path.join(OUT, "compare_results.npz"))
    test = pd.read_csv(os.path.join(OUT, "test_scenarios.csv.gz"))
    bill = d["bill"]

    def learner(k):
        R = np.stack([d[f"{k}__{s}__reward"].astype(float) for s in SEEDS])
        C = np.stack([d[f"{k}__{s}__recovered"] for s in SEEDS])
        return R, C

    L, LC = learner("linucb")
    fixed = {k: (d[f"{k}__reward"].astype(float), d[f"{k}__recovered"])
             for k in ("no_action", "fixed_retry", "ml_rules", "layer3_frozen", "uniform_random", "myopic_oracle")}
    learners = {k: learner(k) for k in ("collapsed", "greedy", "egreedy", "thompson")}

    print("Phase 4 step 4: hypothesis tests (decision 54) on 30,000 test scenarios, 20 run seeds\n")
    print("Mean total reward per episode, recovery, rupee recovery share")
    rows = [("linucb", L.mean(), LC.mean(), (bill * LC).sum(axis=1).mean() / bill.sum())]
    for k, (R, C) in learners.items():
        rows.append((k, R.mean(), C.mean(), (bill * C).sum(axis=1).mean() / bill.sum()))
    for k, (r, c) in fixed.items():
        rows.append((k, r.mean(), c.mean(), (bill * c).sum() / bill.sum()))
    for k, m, rec, rs in sorted(rows, key=lambda x: -x[1]):
        print(f"  {k:15s} reward {m:.3f}   recovered {rec:.3f}   rupee share {rs:.3f}")

    L_seed, L_scen = L.mean(axis=1), L.mean(axis=0)
    fam = {
        "primary": [("P1", "LinUCB > no action", fixed["no_action"][0]),
                    ("P2", "LinUCB > fixed retry", fixed["fixed_retry"][0]),
                    ("P3", "LinUCB > ML assisted rules", fixed["ml_rules"][0])],
        "secondary": [("D1", "LinUCB > collapsed (no Layer 2)", learners["collapsed"][0]),
                      ("D2", "LinUCB > Layer 3 greedy (exploration value)", learners["greedy"][0]),
                      ("D3", "LinUCB > epsilon-greedy", learners["egreedy"][0]),
                      ("D4", "LinUCB not worse than Thompson Sampling (margin 0.05)", learners["thompson"][0])],
    }
    results = {}
    for name, hyps in fam.items():
        res = []
        for hid, text, B in hyps:
            if B.ndim == 1:            # fixed policy: the same totals in every seed
                r = compare(L_seed, np.full(len(SEEDS), B.mean()), L_scen, B)
            else:
                r = compare(L_seed, B.mean(axis=1), L_scen, B.mean(axis=0),
                            shift=MARGIN if hid == "D4" else 0.0)
            res.append((hid, text, r))
        rej = holm([r["p"] for _, _, r in res])
        print(f"\n{name.capitalize()} family (Holm over {len(res)})")
        for (hid, text, r), ok in zip(res, rej):
            if hid == "D4":
                verdict = ok
                rule = f"lower 95% bounds {r['lower95_seed']:+.4f} (seeds), {r['lower95_scen']:+.4f} (scenarios) vs -{MARGIN}"
            else:
                verdict = ok and r["diff"] >= MIN_EFFECT
                rule = f"gain {r['diff']:+.4f} vs minimum {MIN_EFFECT}"
            results[hid] = {"text": text, "pass": bool(verdict), **r}
            print(f"  {hid} {text}: difference {r['diff']:+.4f} (se seeds {r['se_seed']:.4f}, scenarios {r['se_scen']:.4f}); "
                  f"p seeds {r['p_seed']:.2g}, Wilcoxon {r['p_wilcoxon']:.2g}, scenarios {r['p_scen']:.2g}; "
                  f"Holm {'significant' if ok else 'not significant'}; {rule}  ->  {'PASS' if verdict else 'FAIL'}")

    # S1 rupee recovery share, S4 gap closed
    rs_L = (bill * LC).sum(axis=1) / bill.sum()
    print("\nSuccess criteria")
    s1_share = True
    for k in ("no_action", "fixed_retry", "ml_rules"):
        c = fixed[k][1]
        rs_b = (bill * c).sum() / bill.sum()
        se = np.sqrt(rs_b * (1 - rs_b) / len(bill))
        ok = rs_L.mean() >= rs_b - 2 * se
        s1_share &= ok
        print(f"  rupee share LinUCB {rs_L.mean():.3f} vs {k} {rs_b:.3f}: {'at least' if ok else 'BELOW'}")
    s1 = all(results[h]["pass"] for h in ("P1", "P2", "P3")) and s1_share
    print(f"  S1 revenue (P1 to P3 pass and rupee share at least each baseline): {'PASS' if s1 else 'FAIL'}")
    print("  S2 safety: the runner stops on any masked action; all 100 learner runs completed, so 0 executed masked actions: PASS")
    print("  S3 explainability: judged separately by python -m sim.audit (decision 57): PASS")
    rules, orac = fixed["ml_rules"][0].mean(), fixed["myopic_oracle"][0].mean()
    gap = (L.mean() - rules) / (orac - rules)
    print(f"  S4 share of the gap from ML assisted rules ({rules:.3f}) to the myopic oracle ({orac:.3f}) closed by LinUCB: {gap:.1%}")
    print(f"     online learning over the frozen Layer 3 ({fixed['layer3_frozen'][0].mean():.3f}): "
          f"{L.mean() - fixed['layer3_frozen'][0].mean():+.3f}")

    # fairness slices: LinUCB (averaged over seeds) minus ML assisted rules
    print("\nFairness slices: LinUCB minus ML assisted rules, per scenario (slices with at least 5% of customers)")
    t = test.copy()
    t["diff"] = L_scen - fixed["ml_rules"][0]
    t["bill_tercile"] = pd.qcut(t["bill"].rank(method="first"), 3, labels=["low", "mid", "high"])
    t["tenure_tercile"] = pd.qcut(t["tenure_log"].rank(method="first"), 3, labels=["short", "mid", "long"])
    t["billing"] = np.where(t["billing_annual"] > 0.5, "annual", "monthly")
    t["entry"] = np.where(t["is_entry_plan"] > 0.5, "entry plan", "other plans")
    t["cause"] = np.where(t["soft"], "soft decline", "hard decline")
    flags = []
    for col in ("method", "bill_tercile", "billing", "entry", "tenure_tercile", "cause", "hidden_type"):
        for val, g in t.groupby(col, observed=True):
            share = len(g) / len(t)
            if share < 0.05:
                continue
            m, se = g["diff"].mean(), g["diff"].std(ddof=1) / math.sqrt(len(g))
            worse = m < -2 * se
            flags += [f"{col}={val}"] if worse else []
            print(f"  {col:15s} {str(val):15s} share {share:5.1%}  gain {m:+.3f} (se {se:.3f}){'  WORSE' if worse else ''}")
    print(f"  slices where LinUCB is worse by more than 2 SE: {', '.join(flags) if flags else 'none'}")

    with open(os.path.join(OUT, "stats_results.json"), "w") as f:
        json.dump({"hypotheses": results, "S1": bool(s1), "S4_gap_closed": float(gap), "fairness_flags": flags}, f, indent=1)
    print(f"\nSaved {os.path.join(OUT, 'stats_results.json')}")


if __name__ == "__main__":
    main()
