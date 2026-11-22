"""Respond mode checks R1 to R5 (decisions 81 to 85).

R1a and R1b compare respond mode with the demo pipeline. Layer 5 rotates between equal phrase variants
by a hash of the decision id (decision 66), and respond mode's ids come from a hash of the request
(decision 83), so these two checks pass the scenario seed as the key; everything else is computed by
respond mode itself.
"""
import json
import math
import sqlite3

import pytest
from fastapi.testclient import TestClient

from demo.app import create_app
from demo.paths import asset, enter_simulator
from demo.pipeline import Layer5, decide
from demo.respond import FailureEvent, Responder
from demo.world import load_world

enter_simulator()
N = 2000
TOL = 1e-9


@pytest.fixture(scope="module")
def responder(tmp_path_factory):
    r = Responder(db_path=str(tmp_path_factory.mktemp("r") / "respond.sqlite"))
    yield r
    r.close()


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    d = tmp_path_factory.mktemp("c")
    return TestClient(create_app("B", db_path=str(d / "demo.sqlite"), respond_db=str(d / "respond.sqlite")))


def request_from(ep):
    """A request holding only what the scenario shows on its failure day."""
    sc, f, st = ep.sc, ep.sc["features"], ep.state
    return FailureEvent.model_validate({
        "payment": {"amount_inr": sc["bill"], "method": sc["method"], "error_reason": sc["code"],
                    "failure_day_of_month": sc["day_of_month"]},
        "plan": {"annual": bool(f["billing_annual"]), "entry_plan": bool(f["is_entry_plan"])},
        "dunning": {"days_since_first_failure": 0, "attempts_so_far": 0, "days_since_last_attempt": 0,
                    "emails_sent_7d": f["emails_sent_7d"], "days_to_access_cutoff": f["days_to_access_cutoff"],
                    "discount_used_12m": st["discount_used_12m"]},
        "customer": {"tenure_months": math.exp(f["tenure_log"]), "expected_remaining_periods": f["expected_remaining_months"],
                     "engagement_score": f["engagement_score"], "past_email_open_rate": f["past_email_open_rate"],
                     "prior_failures_90d": f["prior_failures_90d"], "historical_recovery_rate": f["historical_recovery_rate"],
                     "prior_cancellation_count": f["prior_cancellation_count"]}})


def same(mine, words, rec, w):
    assert mine["chosen_arm"] == rec["chosen_arm"]
    assert mine["masked_arms"] == rec["masked_arms"]
    assert mine["cause_probabilities"] == rec["cause_probabilities"]
    assert abs(mine["predicted_reward"] - rec["predicted_reward"]) <= TOL
    for a, s in rec["arm_scores"].items():
        assert abs(mine["arm_scores"][a]["score"] - s["score"]) <= TOL
    assert json.dumps(words, ensure_ascii=False) == json.dumps(w, ensure_ascii=False)


def test_r1_equivalence_with_the_pipeline(responder):
    from sim.engine import Episode
    w, l5 = load_world("B"), Layer5()
    ts = w.cfg["seeds"]["test_set"]
    day0 = later = 0
    s = ts["start"]
    while day0 < N or later < N:
        ep = Episode(w.cfg, w.gen, w.rm, s)
        first = True
        while not ep.done:
            state = dict(ep.state)
            if first and day0 < N:
                f, st = responder.features(request_from(ep))
                rec, words, _, obs = decide(w, ep, l5)
                assert f == obs["features"]                                   # layers 1 and 2 (R1a)
                same(*responder.decide(f, st, s), rec.to_json(), words)       # layers 4 and 5 (R1a)
                day0 += 1
            else:
                rec, words, _, obs = decide(w, ep, l5)
                if not first and later < N:
                    same(*responder.decide(obs["features"], state, s), rec.to_json(), words)   # R1b
                    later += 1
            first = False
        s += 1
    assert day0 == N and later == N


BASE = json.load(open(asset("presets.json")))[0]["request"]


def variant(**changes):
    r = json.loads(json.dumps(BASE))
    for path, v in changes.items():
        sec, key = path.split("__")
        r[sec][key] = v
    return r


def count(client):
    return client.app.state.responder.db.execute("SELECT COUNT(*) FROM responses").fetchone()[0]


@pytest.mark.parametrize("bad", [
    variant(payment__error_reason="card_declined"), variant(payment__method="netbanking"),
    variant(payment__amount_inr=0), variant(payment__amount_inr=-5), variant(customer__engagement_score=1.5),
    variant(customer__past_email_open_rate=-0.1), variant(customer__historical_recovery_rate=2),
    variant(dunning__days_to_access_cutoff=0), variant(dunning__attempts_so_far=-1), variant(customer__prior_failures_90d=-2)])
def test_r2_malformed_requests_refused(client, bad):
    before = count(client)
    assert client.post("/api/respond", json=bad).status_code == 422
    assert count(client) == before


MASK_CASES = {   # every rule in sim.masks.allowed_arms: request change -> blocked actions
    "fraud": (variant(payment__method="card", payment__error_reason="payment_risk_check_failed"), {5, 6}),
    "grace": (variant(dunning__grace_used=1), {5}),
    "discount": (variant(dunning__discount_used_12m=1), {6}),
    "prompts": (variant(dunning__update_prompts_sent=2), {4}),
    "escalation": (variant(dunning__escalations=1), {7}),
    "retry_limit": (variant(dunning__attempts_so_far=8), {1, 2}),
    "debit_pending": (variant(dunning__debit_pending=True), {1, 2}),
    "upi_same_day": (variant(dunning__upi_retries_today=3), {1}),
}


@pytest.mark.parametrize("name", list(MASK_CASES))
def test_r3_masks_hold(client, name):
    req, blocked = MASK_CASES[name]
    rec = client.post("/api/respond", json=req).json()["record"]
    masked = {m["arm"]: m["reason"] for m in rec["masked_arms"]}
    assert blocked <= set(masked) and all(masked[a] for a in blocked)
    assert rec["chosen_arm"] not in masked


def test_r4_reproducible_and_read_only(client):
    req = variant(customer__tenure_months=15)
    before = count(client)
    a, b = client.post("/api/respond", json=req).json(), client.post("/api/respond", json=req).json()
    assert a == b and a["hash_verified"]
    assert count(client) == before + 1
    db = client.app.state.responder.db
    for sql in ("UPDATE responses SET record = '{}'", "DELETE FROM responses"):
        with pytest.raises(sqlite3.DatabaseError):
            db.execute(sql)
    db.rollback()


def test_r5_range_flags(client):
    assert client.post("/api/respond", json=BASE).json()["range_flags"] == []
    flagged = {f["feature"] for f in client.post("/api/respond", json=variant(payment__amount_inr=100000)).json()["range_flags"]}
    assert {"amount_log", "one_over_bill"} <= flagged
