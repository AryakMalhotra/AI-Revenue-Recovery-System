"""Step 2 checks. Run with:  python -m pytest tests -q
or print the calibration report with:  python -m tests.test_generator
"""
import copy
import math
import numpy as np
import pytest

from sim.config import load
from sim.features import ALL, CAUSES
from sim.generator import Generator, history_features

CFG = load("config/simulator.yaml")
GEN = Generator(CFG)
N = 5000
DF = GEN.batch(CFG["seeds"]["small_batch"]["start"], N)


def test_same_seed_same_scenario():
    a, b = GEN.scenario(42), GEN.scenario(42)
    assert a["features"] == b["features"] and a["true_cause"] == b["true_cause"]


def test_29_finite_features():
    assert np.isfinite(DF[ALL].to_numpy()).all()


def test_probabilities_sum_to_one():
    s = DF[[f"p_{c}" for c in CAUSES]].sum(axis=1)
    assert np.allclose(s, 1.0)


def test_expired_and_do_not_honor_only_on_cards():
    non_card = DF[DF.method != "card"]
    assert (non_card.p_expired_card == 0).all() and (non_card.p_do_not_honor == 0).all()
    assert not non_card.true_cause.isin(["expired_card", "do_not_honor"]).any()


def test_bills_below_rbi_threshold():
    assert DF.bill.max() <= 15000


def test_layer2_accuracy_near_target():
    target = CFG["population"]["layer2_top_guess_accuracy"]["value"]
    assert abs(DF.top_guess_right.mean() - target) < 0.03


def test_layer2_calibration_error():
    """T5: Layer 2's expected calibration error is at most 0.01 with the knob at 0, and within
    0.01 of its set value otherwise (200,000 draws of Layer 2 alone)."""
    target = CFG["population"]["layer2_target_ece"]["value"]
    conf, hit, _ = GEN.layer2_sample(200_000, 3)
    assert abs(Generator.ece(conf, hit) - target) <= 0.01
    cfg0 = copy.deepcopy(CFG)
    cfg0["population"]["layer2_target_ece"]["value"] = 0.0
    g0 = Generator(cfg0)
    assert g0.temperature == 1.0
    conf, hit, _ = g0.layer2_sample(200_000, 4)
    assert Generator.ece(conf, hit) <= 0.01


def test_true_cause_is_drawn_from_the_calibrated_belief():
    """Decision 36: the share of each true cause matches the average calibrated belief q."""
    q = DF[[f"q_{c}" for c in CAUSES]].mean()
    share = DF.true_cause.value_counts(normalize=True).reindex(CAUSES).fillna(0)
    assert np.allclose(q.values, share.values, atol=0.02)


def test_history_uses_only_past_events():
    """Decision 16: adding events on or after the decision day must not change any feature."""
    sc = GEN.scenario(7)
    before = history_features(sc["log"], as_of=0)
    future = copy.deepcopy(sc["log"]) + [
        {"type": "failure", "day": 0, "recovered": False},
        {"type": "failure", "day": 5, "recovered": True},
        {"type": "message", "day": 1, "dunning": True, "opened": True},
        {"type": "usage", "day": 2, "score": 1.0},
        {"type": "cancellation", "day": 3},
    ]
    assert history_features(future, as_of=0) == before


def test_hidden_type_share():
    share = (DF.hidden_type != "none").mean()
    assert abs(share - CFG["hidden_types"]["total_share"]["value"]) < 0.02


def report():
    print(f"Scenarios: {N}")
    print("\nPayment method of failed payments:")
    print(DF.method.value_counts(normalize=True).round(3).to_string())
    print("\nTrue cause mix (all methods):")
    print(DF.true_cause.value_counts(normalize=True).reindex(CAUSES).round(3).to_string())
    print(f"\nSoft decline share: {DF.soft.mean():.3f}   (Phase 1 and Solidgate: 0.70 to 0.90)")
    print(f"Layer 2 top guess right: {DF.top_guess_right.mean():.3f}   (target 0.75)")
    conf, hit, _ = GEN.layer2_sample(200_000, 3)
    print(f"Layer 2 calibration error: {Generator.ece(conf, hit):.3f}   (target "
          f"{CFG['population']['layer2_target_ece']['value']}; temperature {GEN.temperature:.3f})")
    print(f"Tenure: median {np.exp(DF.tenure_log).median():.1f} months  (KKBox 33.9, decision 42)")
    print(f"Annual billing: {DF.billing_annual.mean():.3f}   Entry plans: {DF.is_entry_plan.mean():.3f}")
    print(f"Bill: median {DF.bill.median():.0f}, max {DF.bill.max():.0f}")
    print(f"Monthly churn: median {DF.monthly_churn.median():.3f}  (anchor 0.15)")
    rm = DF.remaining_months
    print(f"Remaining months: median {rm.median():.1f}, 10th pct {rm.quantile(.1):.1f}, 90th pct {rm.quantile(.9):.1f}")
    print(f"Hidden types: {(DF.hidden_type != 'none').mean():.3f}  (target 0.15)")
    print(f"Prior failures in 90 days, mean: {DF.prior_failures_90d.mean():.2f}")
    print(f"Past email open rate, mean: {DF.past_email_open_rate.mean():.3f}  (India average 0.258)")


if __name__ == "__main__":
    report()
