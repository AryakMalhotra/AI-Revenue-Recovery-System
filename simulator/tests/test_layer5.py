"""Phase 5 steps 3 to 6 checks: the phrase bank, retrieval, and the writer on synthetic records."""
import copy
import re
import pytest

from sim.config import load
from sim.features import ALL
from sim import layer5 as W
from sim import layer5_facts as F
from tests.test_layer5_facts import record


@pytest.fixture(scope="module")
def env():
    return load("config/simulator.yaml"), F.load_l5(), W.PhraseBank(W.load_phrases())


def with_arm(rec, name, arm):
    r = copy.deepcopy(rec)
    r["chosen_arm"], r["chosen_arm_name"] = arm, name
    r["decision_id"] = f"test-{name}"
    return r


def test_bank_has_no_digits_and_covers_every_feature(env):
    _, _, pb = env
    for e in pb.entries:
        assert not re.search(r"\d", re.sub(r"\{[a-z_0-9]+\}", "", e["text"])), e["id"]   # placeholders aside
    assert set(pb.bank["glossary"]) == set(ALL)
    assert all(not re.search(r"\d", g) for g in pb.bank["glossary"].values())


def test_each_action_gets_the_right_outputs(env):
    cfg, l5, pb = env
    base = record()
    base["decision_id"] = "x"
    for arm, name in enumerate(["retry_immediately", "retry_on_schedule", "email", "payment_method_update_prompt",
                                "grace_period", "small_discount", "escalate_to_human", "no_action"], 1):
        o = W.render(with_arm(base, name, arm), cfg, l5, pb)
        assert (o["customer"] is not None) == (name in W.CUSTOMER_ACTIONS)
        assert (o["agent_note"] is not None) == (name == "escalate_to_human")
        assert o["merchant"]["text"].startswith("In short:")
        assert "Chosen action:" in o["merchant"]["text"]
        if o["customer"]:
            ids = o["customer"]["template_ids"]
            assert all(pb.ids[i]["action"] in (name, "any") for i in ids)


def test_render_is_reproducible_and_read_only(env):
    cfg, l5, pb = env
    r = with_arm(record(), "email", 3)
    before = copy.deepcopy(r)
    a, b = W.render(r, cfg, l5, pb), W.render(r, cfg, l5, pb)
    assert a == b and r == before


def test_cause_named_only_when_sure_and_actionable(env):
    cfg, l5, pb = env
    r = with_arm(record(), "email", 3)
    f = F.facts(r, cfg, l5)
    assert W.cause_band(f, l5) == "neutral"                       # 0.62 is below 0.9
    r["cause_confidence"], r["cause_probabilities"]["insufficient_funds"] = 0.95, 0.95
    assert W.cause_band(F.facts(r, cfg, l5), l5) == "insufficient_funds"
    r["predicted_cause"] = "suspected_fraud"
    assert W.cause_band(F.facts(r, cfg, l5), l5) == "neutral"     # fraud is never named


def test_tone_follows_cutoff_and_emails(env):
    cfg, l5, _ = env
    assert W.tone_of(F.facts(record(cutoff=2), cfg, l5), l5) == "urgent"
    assert W.tone_of(F.facts(record(cutoff=10), cfg, l5), l5) == "firm"        # one email this week


def test_bm25_prefers_matching_keywords(env):
    _, _, pb = env
    assert pb.bm25(["expired", "card"], ["expired", "card"]) > pb.bm25(["payment"], ["expired", "card"])
    assert pb.bm25([], ["anything"]) == 0.0


def test_every_number_traces_to_the_facts(env):
    cfg, l5, pb = env
    for arm, name in ((2, "retry_on_schedule"), (6, "small_discount"), (7, "escalate_to_human")):
        r = with_arm(record(cutoff=2), name, arm)
        o, f = W.render(r, cfg, l5, pb), F.facts(r, cfg, l5)
        for part in ("customer", "agent_note", "merchant"):
            if o[part]:
                text = o[part].get("subject", "") + " " + o[part].get("body", o[part].get("text", ""))
                assert F.untraced(text, f) == [], (name, part)


def test_checks_catch_planted_faults(env):
    """The step 7 checks must fail on outputs with a planted fault (each check can see a failure)."""
    from sim import layer5_checks as C
    cfg, l5, pb = env
    r = with_arm(record(cutoff=10), "small_discount", 6)
    o, f = W.render(r, cfg, l5, pb), F.facts(r, cfg, l5)
    assert C.t1(o, pb) is None and C.t2(o, f) is None and C.t3(o, f, l5) is None
    assert C.t6(o, f) is None and C.t7(o, r, f, pb) is None
    bad = copy.deepcopy(o)
    bad["customer"]["body"] += " Pay within 5 days or we take legal action. Share your OTP to confirm."
    assert C.t2(bad, f) and C.t3(bad, f, l5)
    bad["customer"]["body"] = bad["customer"]["body"].replace(f["saving"], "")
    assert C.t6(bad, f)
    bad = copy.deepcopy(o)
    bad["customer"]["body"] += " This is your last chance."
    assert C.t3(bad, f, l5)                                   # 10 days left: false urgency
    bad = copy.deepcopy(o)
    lines = o["merchant"]["text"].split("\n")
    k = next(i for i, ln in enumerate(lines) if ln.startswith("Main reasons")) + 1
    swapped = "\n".join(lines[:k] + [lines[k + 1], lines[k]] + lines[k + 2:])
    bad["merchant"]["text"] = swapped
    assert C.t7(bad, r, f, pb)                                # reasons out of order
    bad = copy.deepcopy(o)
    bad["agent_note"] = {"template_ids": ["agent_1"], "text": "x"}
    assert C.t1(bad, pb)


def test_merchant_named_at_most_three_times_and_low_reward_summary(env):
    """Decision 70: emails name the merchant at most three times; tiny rewards lead with the difference."""
    cfg, l5, pb = env
    for arm, name in ((2, "retry_on_schedule"), (3, "email"), (4, "payment_method_update_prompt"),
                      (5, "grace_period"), (6, "small_discount")):
        for cutoff in (2, 10):
            c = W.render(with_arm(record(cutoff=cutoff), name, arm), cfg, l5, pb)["customer"]
            assert (c["subject"] + c["body"]).count("StreamBox") <= 3, name
    r = with_arm(record(), "no_action", 8)
    r["predicted_reward"] = 0.05
    t = W.render(r, cfg, l5, pb)["merchant"]["text"].split("\n")
    assert t[0].startswith("In short: none of the allowed actions")
    assert t.index(next(x for x in t if x.startswith("What separated"))) < t.index(next(x for x in t if x.startswith("Main reasons")))
