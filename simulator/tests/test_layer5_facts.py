"""Phase 5 step 2 checks: the fact table only holds record fields and named settings, rounded as stated."""
import copy
import pytest

from sim.config import load
from sim.features import ALL, CAUSES
from sim import layer5_facts as F


def record(bill=499.0, upi=1.0, enach=0.0, cutoff=14, arm=3):
    cv = {k: 0.0 for k in ALL}
    cv.update(one_over_bill=1 / bill, pm_upi_autopay=upi, pm_enach=enach, days_to_access_cutoff=float(cutoff),
              attempt_number=2.0, emails_sent_7d=1.0)
    probs = dict(zip(CAUSES, [0.62, 0.0, 0.0, 0.3, 0.005, 0.075]))
    return {"simulated_day": 3, "context_vector": cv, "predicted_cause": "insufficient_funds",
            "cause_confidence": 0.62, "cause_probabilities": probs, "chosen_arm": arm, "chosen_arm_name": "email",
            "predicted_reward": 0.41234, "masked_arms": [{"arm": 5, "name": "grace_period", "reason": "grace period already used this cycle"}],
            "top_feature_contributions": [{"feature": "p_insufficient_funds", "value": 0.62, "contribution": 0.0456},
                                          {"feature": "days_to_access_cutoff", "value": 14.0, "contribution": -0.0214}],
            "why_not_runner_up": {"runner_up": 2, "name": "retry_on_schedule", "score_gap": 0.01849,
                                  "features": [{"feature": "attempt_number", "favours_chosen_by": 0.0123}]}}


@pytest.fixture(scope="module")
def cfgs():
    return load("config/simulator.yaml"), F.load_l5()


def test_amount_discount_and_rounding(cfgs):
    cfg, l5 = cfgs
    f = F.facts(record(499.0), cfg, l5)
    assert f["amount"] == "₹499" and f["discount_pct"] == "10"
    assert f["discounted_amount"] == "₹449" and f["saving"] == "₹50"          # 449.1 -> 449
    f = F.facts(record(1499.0), cfg, l5)
    assert f["amount"] == "₹1,499" and f["discounted_amount"] == "₹1,349"     # 1349.1 -> 1349
    assert F.round_half_up(0.125, 2) == F.round_half_up(0.13, 2)               # halves round up
    assert F.fixed(-0.0214, 3) == "-0.021"


def test_methods_and_settings(cfgs):
    cfg, l5 = cfgs
    assert F.facts(record(upi=0.0, enach=1.0), cfg, l5)["method_name"] == "e-NACH bank mandate"
    assert F.facts(record(upi=0.0, enach=0.0), cfg, l5)["method"] == "card"
    f = F.facts(record(), cfg, l5)
    assert f["grace_days"] == "7" and f["notice_hours"] == "24" and f["merchant"] == "StreamBox"


def test_traceability_check_catches_invented_numbers(cfgs):
    cfg, l5 = cfgs
    f = F.facts(record(), cfg, l5)
    ok = "Your payment of ₹499 to StreamBox did not go through. Access continues for 14 days."
    assert F.untraced(ok, f) == []
    assert F.untraced("Pay ₹500 within 5 days.", f) == ["500", "5"]
    assert F.untraced("Score gap 0.018, probability 0.62, contribution 0.046.", f) == []


def test_facts_never_change_the_record(cfgs):
    cfg, l5 = cfgs
    r = record()
    before = copy.deepcopy(r)
    F.facts(r, cfg, l5)
    assert r == before
