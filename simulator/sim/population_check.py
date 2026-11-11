"""Phase 3, Stage A: population checks K1 to K6 against KKBox and Telco (decision 39).

    python -m sim.population_check

Reads the Kaggle files in data/phase0 (kept out of Git):
    WA_Fn-UseC_-Telco-Customer-Churn.csv, members_v3.csv, train_v2.csv, transactions_v2.csv
and compares them with 10,000 simulated customers (first 10,000 test set seeds, current config).

The measurement method was fixed in the Phase 3 doc before the data was opened:
- Telco churn is a monthly rate ("left within the last month"); tenure 0 is dropped from fits;
  annual = One year contract.
- KKBox users are those in train_v2 (memberships expiring in March 2017). The plan comes from the
  EXPIRING transaction: the latest one whose membership_expire_date is in March 2017 and whose
  transaction_date is on or before it (so the renewal, which only renewers have, never labels the plan).
  30 or 31 days = monthly, 360 days or more = annual. Tenure = registration_init_time to 31 Mar 2017.
- KKBox annual churn at renewal p is turned into a monthly rate 1 - (1 - p) ** (1 / 12).
- K3 slopes are fitted within the monthly group only, over tenure deciles: log churn rate on
  log mean tenure, weighted by count.
- A KKBox group with fewer than 500 users is "not computable", never a pass or a fail.
- K5 counts KKBox cancellations over the span transactions_v2 covers, scaled to a year.
"""
import math
import os
import sys

import numpy as np
import pandas as pd

from .config import load
from .generator import Generator

DATA = os.path.join("data", "phase0")
FILES = {"telco": "WA_Fn-UseC_-Telco-Customer-Churn.csv", "members": "members_v3.csv",
         "train": "train_v2.csv", "transactions": "transactions_v2.csv"}
MIN_GROUP = 500
SIM_N = 10_000
REF_DATE = pd.Timestamp("2017-03-31")
DAYS_PER_MONTH = 30.44

# Phase 2 values the locked thresholds were checked against (now config parameters, decision 42)
SIM_TENURE_MEDIAN_PHASE2 = 8.0
SIM_TENURE_SLOPE_PHASE2 = -0.2


def monthly_from_period(p, months):
    """Churn p over a period of `months` months, as a constant monthly rate."""
    return 1 - (1 - p) ** (1 / months)


def slope_fit(tenure_months, churned, bins=10):
    """Weighted least squares slope of log churn rate on log mean tenure over tenure deciles."""
    df = pd.DataFrame({"t": np.asarray(tenure_months, float), "c": np.asarray(churned, float)})
    df = df[df.t > 0]
    df["bin"] = pd.qcut(df.t.rank(method="first"), bins, labels=False)
    g = df.groupby("bin").agg(t=("t", "mean"), rate=("c", "mean"), n=("c", "size"))
    g = g[g.rate > 0]
    if len(g) < 3:
        return float("nan"), g
    x, y, w = np.log(g.t.values), np.log(g.rate.values), g.n.values.astype(float)
    xm, ym = np.average(x, weights=w), np.average(y, weights=w)
    slope = np.sum(w * (x - xm) * (y - ym)) / np.sum(w * (x - xm) ** 2)
    return float(slope), g


def between(v, a, b):
    lo, hi = min(a, b), max(a, b)
    return lo <= v <= hi


def need(path):
    if not os.path.exists(path):
        sys.exit(f"Missing {path}. Put the Kaggle files in {DATA} (see the Phase 3 doc).")
    return path


# ------------------------------------------------------------ simulator side
def simulator_sample(cfg):
    gen = Generator(cfg)
    start = cfg["seeds"]["test_set"]["start"]
    rows = []
    for s in range(start, start + SIM_N):
        sc = gen.scenario(s)
        f = sc["features"]
        tenure = math.exp(f["tenure_log"])
        rows.append({"tenure": tenure, "annual": bool(f["billing_annual"]),
                     "entry": bool(f["is_entry_plan"]), "churn": sc["monthly_churn"],
                     "engagement": f["engagement_score"],
                     "cancels": f["prior_cancellation_count"]})
    return pd.DataFrame(rows), cfg["population"]["churn_annual_multiplier"]["value"]


# ------------------------------------------------------------ Telco
def telco():
    df = pd.read_csv(need(os.path.join(DATA, FILES["telco"])))
    df["churned"] = (df["Churn"].str.strip() == "Yes").astype(int)
    services = ["PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
                "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
    df["services"] = sum((df[c].astype(str).str.strip() == "Yes").astype(int) for c in services)
    return df


# ------------------------------------------------------------ KKBox
def kkbox():
    train = pd.read_csv(need(os.path.join(DATA, FILES["train"])))
    users = set(train.msno)
    tx = pd.read_csv(need(os.path.join(DATA, FILES["transactions"])),
                     usecols=["msno", "payment_plan_days", "is_auto_renew", "transaction_date",
                              "membership_expire_date", "is_cancel"])
    tx = tx[tx.msno.isin(users)]
    span = (pd.to_datetime(tx.transaction_date.astype(str), format="%Y%m%d", errors="coerce"))
    tx_lo, tx_hi = span.min(), span.max()

    exp_ = tx[(tx.membership_expire_date >= 20170301) & (tx.membership_expire_date <= 20170331)
              & (tx.transaction_date <= tx.membership_expire_date)]
    exp_ = exp_.sort_values(["msno", "transaction_date"]).groupby("msno").tail(1)

    cancels = tx.groupby("msno").is_cancel.sum()

    reg = []
    for chunk in pd.read_csv(need(os.path.join(DATA, FILES["members"])),
                             usecols=["msno", "registration_init_time"], chunksize=1_000_000):
        reg.append(chunk[chunk.msno.isin(users)])
    reg = pd.concat(reg)
    reg["reg"] = pd.to_datetime(reg.registration_init_time.astype(str), format="%Y%m%d", errors="coerce")
    reg["tenure"] = ((REF_DATE - reg.reg).dt.days / DAYS_PER_MONTH).clip(lower=1)

    df = train.merge(exp_[["msno", "payment_plan_days", "is_auto_renew"]], on="msno", how="left")
    df = df.merge(reg[["msno", "tenure"]], on="msno", how="left")
    df["cancels"] = df.msno.map(cancels).fillna(0)
    df["plan"] = np.where(df.payment_plan_days.isin([30, 31]), "monthly",
                          np.where(df.payment_plan_days >= 360, "annual",
                                   np.where(df.payment_plan_days.isna(), "no_expiring_txn", "other")))
    return df, tx_lo, tx_hi


# ------------------------------------------------------------ report
def main():
    global SIM_TENURE_MEDIAN, SIM_TENURE_SLOPE
    cfg = load("config/simulator.yaml")
    SIM_TENURE_MEDIAN = cfg["population"]["tenure_median_months"]["value"]
    SIM_TENURE_SLOPE = cfg["population"]["churn_tenure_slope"]["value"]
    print("Phase 3 Stage A: population checks K1 to K6 (decision 39)")
    print(f"Config: tenure median {SIM_TENURE_MEDIAN:g} (Phase 2: {SIM_TENURE_MEDIAN_PHASE2:g}), "
          f"tenure slope {SIM_TENURE_SLOPE:g} (Phase 2: {SIM_TENURE_SLOPE_PHASE2:g})\n")
    sim, annual_mult = simulator_sample(cfg)
    tel = telco()
    kk, tx_lo, tx_hi = kkbox()

    print("Data loaded")
    print(f"  Simulator: {len(sim):,} customers (test seeds), annual {sim.annual.mean():.1%}")
    print(f"  Telco: {len(tel):,} customers, churn {tel.churned.mean():.1%}")
    print(f"  KKBox: {len(kk):,} train_v2 users, churn {kk.is_churn.mean():.1%}; "
          f"transactions_v2 dates {tx_lo.date()} to {tx_hi.date()}")
    print("  KKBox plan from the expiring transaction: "
          + ", ".join(f"{k} {v:,}" for k, v in kk.plan.value_counts().items()))
    print(f"  KKBox users with a registration date: {kk.tenure.notna().mean():.1%}\n")

    results = {}

    # K1 tenure
    sim_med = sim.tenure.median()
    kk_ten = kk.tenure.dropna()
    tel_med = tel.loc[tel.tenure > 0, "tenure"].median()
    if len(kk_ten) >= MIN_GROUP:
        ratio = sim_med / kk_ten.median()
        k1 = "PASS" if 0.5 <= ratio <= 2 else "FAIL"
    else:
        ratio, k1 = float("nan"), "NOT COMPUTABLE"
    results["K1"] = k1
    print("K1 Tenure median (months)")
    print(f"  Simulator {sim_med:.1f} (generator lognormal median {SIM_TENURE_MEDIAN:g}); "
          f"KKBox {kk_ten.median():.1f}; Telco {tel_med:.1f} (reported)")
    print(f"  Simulator / KKBox = {ratio:.2f}; pass band 0.5 to 2  ->  {k1}")
    if k1 == "FAIL":
        print(f"  Locked adjustment: tenure lognormal median {SIM_TENURE_MEDIAN:g} -> {kk_ten.median():.1f} (KKBox)")
    print("  Quartiles (25/50/75): simulator "
          + " / ".join(f"{q:.1f}" for q in sim.tenure.quantile([.25, .5, .75]))
          + "; KKBox " + " / ".join(f"{q:.1f}" for q in kk_ten.quantile([.25, .5, .75])) + "\n")

    # K2 annual over monthly churn ratio
    t_m = tel.loc[tel.Contract == "Month-to-month", "churned"]
    t_a = tel.loc[tel.Contract == "One year", "churned"]
    t_2 = tel.loc[tel.Contract == "Two year", "churned"]
    tel_ratio = t_a.mean() / t_m.mean()
    km = kk.loc[kk.plan == "monthly", "is_churn"]
    ka = kk.loc[kk.plan == "annual", "is_churn"]
    print("K2 Annual over monthly churn, as monthly rates")
    print(f"  Telco: month to month {t_m.mean():.1%} (n {len(t_m):,}), one year {t_a.mean():.1%} "
          f"(n {len(t_a):,}), two year {t_2.mean():.1%} (n {len(t_2):,}); ratio {tel_ratio:.2f}")
    if len(km) >= MIN_GROUP and len(ka) >= MIN_GROUP:
        ka_monthly = monthly_from_period(ka.mean(), 12)
        kk_ratio = ka_monthly / km.mean()
        print(f"  KKBox: monthly plans {km.mean():.1%} at renewal (n {len(km):,}); annual plans "
              f"{ka.mean():.1%} at renewal (n {len(ka):,}) = {ka_monthly:.2%} a month; ratio {kk_ratio:.2f}")
        direction = tel_ratio < 1 and kk_ratio < 1
        inside = between(annual_mult, tel_ratio, kk_ratio)
        k2 = "PASS" if direction and inside else "FAIL"
        if direction and not inside:
            nearer = min((tel_ratio, kk_ratio), key=lambda r: abs(r - annual_mult))
            print(f"  Locked adjustment: annual_multiplier {annual_mult} -> {nearer:.2f} "
                  f"(nearer dataset); sweep {min(tel_ratio, kk_ratio):.2f} to {max(tel_ratio, kk_ratio):.2f}")
    else:
        print(f"  KKBox: monthly n {len(km):,}, annual n {len(ka):,}; a group is under {MIN_GROUP}")
        k2 = "NOT COMPUTABLE (KKBox)"
        print(f"  Telco alone: direction {'matches' if tel_ratio < 1 else 'does not match'}; "
              f"simulator {annual_mult} vs Telco {tel_ratio:.2f}")
    sim_real = (sim.loc[sim.annual, "churn"].median() / sim.loc[~sim.annual, "churn"].median())
    print(f"  Simulator: annual_multiplier {annual_mult}; realised median ratio {sim_real:.2f} (reported)")
    print(f"  ->  {k2}\n")
    results["K2"] = k2

    # K3 churn vs tenure slope, monthly group only
    tel_mm = tel[(tel.Contract == "Month-to-month") & (tel.tenure > 0)]
    tel_slope, _ = slope_fit(tel_mm.tenure, tel_mm.churned)
    kk_mm = kk[(kk.plan == "monthly") & kk.tenure.notna()]
    print("K3 Churn vs tenure slope (log churn rate on log tenure, monthly group, 10 deciles)")
    print(f"  Telco month to month: slope {tel_slope:.3f} (n {len(tel_mm):,})")
    sim_m = sim[~sim.annual]
    sim_slope = np.polyfit(np.log(sim_m.tenure), np.log(sim_m.churn), 1)[0]
    if len(kk_mm) >= MIN_GROUP:
        kk_slope, _ = slope_fit(kk_mm.tenure, kk_mm.is_churn)
        print(f"  KKBox monthly plans: slope {kk_slope:.3f} (n {len(kk_mm):,})")
        direction = tel_slope < 0 and kk_slope < 0
        inside = between(SIM_TENURE_SLOPE, tel_slope, kk_slope)
        k3 = "PASS" if direction and inside else "FAIL"
        if direction and not inside:
            nearer = min((tel_slope, kk_slope), key=lambda r: abs(r - SIM_TENURE_SLOPE))
            print(f"  Locked adjustment: slope {SIM_TENURE_SLOPE} -> {nearer:.3f} (nearer dataset)")
    else:
        k3 = "NOT COMPUTABLE (KKBox)"
    print(f"  Simulator: slope parameter {SIM_TENURE_SLOPE}; realised fit {sim_slope:.3f} (reported)")
    print(f"  ->  {k3}\n")
    results["K3"] = k3

    # K4 engagement (reported only)
    by_s = tel.groupby("services").churned.agg(["mean", "size"])
    # rank correlations computed directly (no scipy dependency)
    rho = by_s["mean"].rank().corr(pd.Series(by_s.index, index=by_s.index, dtype=float).rank())
    sim_rho = sim.engagement.rank().corr(sim.churn.rank())
    print("K4 Engagement vs churn (reported only)")
    print("  Telco churn by number of services: "
          + ", ".join(f"{i}: {r['mean']:.0%} (n {int(r['size'])})" for i, r in by_s.iterrows()))
    print(f"  Telco rank correlation across counts {rho:.2f}; simulator engagement vs churn {sim_rho:.2f}\n")

    # K5 prior cancellations (reported only)
    span_years = max((tx_hi - tx_lo).days, 1) / 365.25
    kk_rate = kk.cancels.mean() / span_years
    sim_rate = sim.cancels.sum() / (sim.tenure.sum() / 12)
    any_c = kk.cancels > 0
    print("K5 Cancellations per customer per year (reported only)")
    print(f"  KKBox {kk_rate:.3f} over a {span_years * 12:.1f} month window; simulator {sim_rate:.3f}; "
          f"ratio {sim_rate / kk_rate if kk_rate > 0 else float('nan'):.2f} (0.5 to 2 noted)")
    print(f"  KKBox churn with a cancellation {kk.loc[any_c, 'is_churn'].mean():.1%} (n {any_c.sum():,}) "
          f"vs without {kk.loc[~any_c, 'is_churn'].mean():.1%}; the simulator has no such link\n")

    # K6 overall churn level (reported only)
    print("K6 Overall monthly churn (reported only)")
    print(f"  Telco {tel.churned.mean():.1%}; KKBox monthly plans {km.mean():.1%}; "
          f"simulator median {sim.churn.median():.1%} (customers who just had a failed payment)")
    if "is_auto_renew" in kk:
        ar = kk[kk.plan == "monthly"].groupby("is_auto_renew").is_churn.agg(["mean", "size"])
        print("  Extra, KKBox monthly plans by auto renew: "
              + ", ".join(f"{int(i)}: {r['mean']:.1%} (n {int(r['size']):,})" for i, r in ar.iterrows()))

    print("\nSummary: " + ", ".join(f"{k} {v}" for k, v in results.items()))


if __name__ == "__main__":
    main()
